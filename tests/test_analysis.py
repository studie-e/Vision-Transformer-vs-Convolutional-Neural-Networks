"""Kiểm thử thống kê ghép cặp RQ1, phân rã lỗi phân cấp/attention RQ2 và độ bền/chi phí RQ3."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.attention_rq2 import (
    build_patch_geometry,
    compute_patch_attention_stats,
    uniform_attention_baseline,
)
from scripts.audit_baselines import mean_std, summarize
from scripts.benchmark_cost import (
    BENCHMARK_CSV_FIELDS,
    DEFAULT_TARGETS,
    count_model_flops,
    run_cost_benchmark,
)
from scripts.paired_analysis import SEEDS, check_correct, compare, paired_effects, paired_errors
from scripts.spatial_robustness import translate
from src.models.resnet import count_parameters
from src.train import factory


def _sample_summary_row(**changes):
    """Sinh một bản ghi kết quả mẫu dùng cho bài kiểm thử gom nhóm thống kê."""
    base = dict(
        model='resnet', ratio='0.10', split='val', protocol_id='recipe',
        train_seed='42', split_seed='2026', params='272474', accuracy='0.8',
    )
    return {**base, **changes}


def test_summarize_statistics_and_validation_guards():
    """Kiểm tra hàm mean_std mẫu, gom nhóm theo protocol/split và từ chối dữ liệu trùng seed hoặc sai miền."""
    avg, sd = mean_std([0.70, 0.72, 0.74])
    assert avg == pytest.approx(0.72) and sd == pytest.approx(0.02)
    assert math.isnan(mean_std([0.85])[1])
    assert all(math.isnan(v) for v in mean_std([]))

    with pytest.raises(ValueError, match='Duplicate'):
        summarize([_sample_summary_row(), _sample_summary_row()])
    grouped = summarize([
        _sample_summary_row(),
        _sample_summary_row(split='test', accuracy='0.4'),
        _sample_summary_row(protocol_id='other', accuracy='0.2'),
    ])
    assert sorted(r['mean_accuracy'] for r in grouped) == [0.2, 0.4, 0.8]

    for invalid in ('nan', 'inf', '-0.1', '1.1'):
        with pytest.raises(ValueError):
            summarize([_sample_summary_row(accuracy=invalid)])


def _synthetic_rq1_rows():
    """Sinh tập dữ liệu giả lập đủ 3 cặp seed ở hai đầu tỷ lệ để kiểm thử chỉ số tương tác I."""
    for idx, (split_seed, train_seed) in enumerate(sorted(SEEDS)):
        for ratio in (0.1, 1.0):
            for model in ('vit', 'vit_conv'):
                gain = (100 * idx if ratio == 0.1 else 50) if model == 'vit_conv' else 0
                yield dict(
                    dataset='cifar100', split='val', ratio=ratio,
                    split_seed=split_seed, train_seed=train_seed,
                    architecture=model, manifest_sha256='a' * 64,
                    correct=3000 + gain, total=5000,
                )


def test_rq1_paired_effects_and_manifest_checks():
    """Kiểm tra phép tính chỉ số tương tác I = Δ(10%) - Δ(100%) và chặn ghép cặp lệch manifest."""
    rows = list(_synthetic_rq1_rows())
    interaction = paired_effects(reversed(rows))[-1]
    assert interaction['metric'] == 'interaction'
    assert [interaction[f'seed_{s}_pp'] for s in (42, 43, 44)] == [-1, 1, 3]
    assert (interaction['mean_pp'], interaction['sd_pp']) == (1, 2)

    with pytest.raises(ValueError, match='Missing paired'):
        paired_effects(rows[1:])
    rows[0]['manifest_sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='Manifest mismatch'):
        paired_effects(rows)


def test_paired_prediction_alignment_and_superclass_decomposition():
    """Xác minh hàm compare sắp xếp lại theo ID ảnh và tách đúng lỗi trong/khác superclass."""
    names = [str(i) for i in range(100)]
    first = dict(
        dataset='cifar100', split='val', train_seed=44, split_seed=2028,
        ratio='0.10', manifest_sha256='a' * 64, class_names=names,
        image_ids=[100, 20], labels=[0, 7], predictions=[1, 7],
        probabilities=np.eye(100)[[1, 7]].tolist(),
    )
    second = dict(
        first, image_ids=[20, 100], labels=[7, 0], predictions=[30, 0],
        probabilities=np.eye(100)[[30, 0]].tolist(),
    )
    hierarchy = dict(classes=names, fine_to_coarse=np.repeat(np.arange(20), 5))
    report = compare(first, second, hierarchy)
    assert report['all_images'] == dict(total=2, both_correct=0, both_wrong=0, first_only=1, second_only=1)
    assert (report['first']['intra_errors'], report['second']['inter_errors']) == (1, 1)

    groups = [r['group'] for r in paired_errors([0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0], [10, 11, 12, 13])]
    assert groups == ['both_correct', 'vit_only_wrong', 'resnet_only_wrong', 'both_wrong']

    second['labels'] = [6, 0]
    with pytest.raises(ValueError, match='labels differ'):
        compare(first, second)


def test_check_correct_handles_cpu_and_cuda_evaluation_counts():
    """Kiểm tra đối chiếu số ảnh đúng giữa tệp dự đoán ghép cặp, registry GPU và phép đo CPU."""
    row = dict(run_id='week2_vit_10_seed42', checkpoint_sha256='a' * 64, correct='2608')
    report = dict(
        eval_device='cpu',
        all_images=dict(both_correct=1989, first_only=618),
        models={'first': dict(run_id=row['run_id'], checkpoint_sha256='a' * 64, registry_correct=2608)},
    )
    check_correct(report, 'first', row, [2607, 2607, 2607])
    with pytest.raises(ValueError, match='CPU validation count'):
        check_correct(report, 'first', row, [2607, 2608, 2607])
    report['eval_device'] = 'cuda'
    with pytest.raises(ValueError, match='GPU count'):
        check_correct(report, 'first', row, [2607, 2607, 2607])


def test_attention_rq2_analytical_uniform_and_identity_limits():
    """Đối chiếu 3 chỉ số attention với nghiệm giải tích của phân bố đều và phân bố đơn vị trên lưới 8x8."""
    dist_grid, local_mask = build_patch_geometry(8, 8, chebyshev_radius=1)
    baseline = uniform_attention_baseline(8, 8, patch_size=4, chebyshev_radius=1)
    assert int(local_mask.sum().item()) == 484
    assert baseline['include_diag']['local_ratio'] == pytest.approx(484 / 4096, abs=1e-9)
    assert baseline['exclude_diag']['local_ratio'] == pytest.approx(420 / (64 * 63), abs=1e-9)
    assert baseline['include_diag']['entropy_nats'] == pytest.approx(math.log(64), abs=1e-9)
    assert baseline['exclude_diag']['entropy_nats'] == pytest.approx(math.log(63), abs=1e-9)

    attn = torch.zeros(2, 4, 65, 65, dtype=torch.float32)
    attn[:, :, :, 0] = 0.2
    attn[:, :, :, 1:] = 0.8 / 64.0
    for diag_mode, include_diag in (('include_diag', True), ('exclude_diag', False)):
        stats = compute_patch_attention_stats(attn, dist_grid, local_mask, include_diag=include_diag)
        ref = baseline[diag_mode]
        assert (stats['distance_sum'] / 2.0).mean().item() == pytest.approx(ref['mean_distance_patches'], abs=1e-5)
        assert (stats['entropy_norm_sum'] / 2.0).mean().item() == pytest.approx(1.0, abs=1e-5)
        assert (stats['local_ratio_sum'] / 2.0).mean().item() == pytest.approx(ref['local_ratio'], abs=1e-5)
        assert (stats['cls_mass_sum'] / 2.0).mean().item() == pytest.approx(0.2, abs=1e-5)

    identity = torch.zeros(1, 4, 65, 65, dtype=torch.float32)
    for i in range(65):
        identity[:, :, i, i] = 1.0
    id_stats = compute_patch_attention_stats(identity, dist_grid, local_mask, include_diag=True)
    assert id_stats['distance_sum'].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert id_stats['entropy_nats_sum'].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert id_stats['local_ratio_sum'].mean().item() == pytest.approx(1.0, abs=1e-6)


def test_reflect_translation_pixel_direction():
    """Kiểm tra hướng dịch ảnh (dx, dy) và chế độ đệm phản chiếu ở rìa tensor."""
    x = torch.arange(9).reshape(1, 1, 3, 3).float()
    assert translate(x, 1, 0)[0, 0, 0].tolist() == [1, 0, 1]
    assert translate(x, 0, -1)[0, 0, :, 0].tolist() == [3, 6, 3]


def test_cost_benchmark_flops_and_cpu_smoke_export(tmp_path):
    """Kiểm tra số tham số, FLOPs/MACs của cả 6 cấu hình chuẩn và cấu trúc CSV/JSON của benchmark chi phí."""
    measured = {}
    for dataset, arch, cfg_path in DEFAULT_TARGETS:
        cfg = yaml.safe_load(Path(cfg_path).read_text(encoding='utf-8'))
        model = factory(cfg['model']['factory'])(cfg)
        flops = count_model_flops(model, architecture=arch)
        measured[(dataset, arch)] = (count_parameters(model), flops['flops'], flops['macs'])

    assert measured[('cifar10', 'resnet')] == (272_474, 81_626_368, 40_813_184)
    assert measured[('cifar10', 'vit')] == (274_282, 40_627_584, 20_313_792)
    assert measured[('cifar10', 'vit_conv')] == (280_218, 42_421_632, 21_210_816)
    assert measured[('cifar100', 'resnet')] == (278_324, 81_637_888, 40_818_944)
    assert measured[('cifar100', 'vit')] == (283_012, 40_644_864, 20_322_432)
    assert measured[('cifar100', 'vit_conv')] == (288_948, 42_438_912, 21_219_456)

    cifar100_targets = tuple(t for t in DEFAULT_TARGETS if t[0] == 'cifar100')
    run_cost_benchmark(
        device='cpu', warmup_iters=1, measure_iters=2, seed=43,
        out_dir=tmp_path, targets=cifar100_targets,
    )
    csv_path = tmp_path / 'cost_benchmark.csv'
    json_path = tmp_path / 'cost_benchmark.json'
    with csv_path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == BENCHMARK_CSV_FIELDS
        rows = list(reader)
    assert len(rows) == 9
    parsed = json.loads(json_path.read_text(encoding='utf-8'))
    assert parsed['summary_by_model']['cifar100_vit_conv']['params_delta_pct_vs_vit'] == 2.1
    assert parsed['summary_by_model']['cifar100_vit_conv']['macs_delta_pct_vs_vit'] == 4.41
