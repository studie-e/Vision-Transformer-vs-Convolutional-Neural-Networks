"""Kiểm thử kết quả thực nghiệm, danh sách test, bảng LaTeX, registry và gói tải từ GitHub."""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess

import pytest
import yaml

from scripts.audit_baselines import (
    OUTPUT,
    check_history,
    check_test,
    check_validation,
    collect,
    generate_tables,
    load_runs,
    write_csv,
)
from scripts.evaluate_test import preflight_baseline, preflight_extension
from scripts.extension_registry import (
    EXPECTED_PARAMS,
    build_run_specs,
    collect_seed,
    init_configs,
    merge_registries,
)
from scripts.fixed_updates_rq4 import (
    EXPECTED_PASSES_COMPLETED_17600,
    EXPECTED_SAMPLES_SEEN_17600,
    build_fixed_updates_specs,
    compute_rq4_comparison,
)
from scripts.paired_analysis import paired_effects
from src.data import manifest_digest
from src.models.resnet import count_parameters
from src.train import factory


def _known_history_and_row():
    """Tạo cặp lịch sử 1 epoch và dòng tổng kết hợp lệ dùng để kiểm thử bộ kiểm toán log."""
    history = [dict(
        epoch='1', global_step='36', train_accuracy=str(1000 / 4500),
        val_accuracy=str(2608 / 5000), train_loss='2', val_loss='2',
        train_seconds='1', epoch_seconds='2', lr='0.0003', peak_cuda_mb='300',
    )]
    row = dict(
        ratio='0.10', best_epoch='1', total='5000', accuracy=str(2608 / 5000),
        correct='2608', split='val', global_step='36', train_seconds_total='1',
    )
    return history, row


def test_check_history_enforces_integer_correct_counts_and_nonnegative_times():
    """Đảm bảo check_history phát hiện accuracy không tương ứng số ảnh nguyên hoặc thời gian âm."""
    history, row = _known_history_and_row()
    assert check_history(history, row, epochs=1) == []

    history[0]['val_accuracy'] = '0.2647'
    assert 'epoch_1:val_accuracy_noninteger_correct' in check_history(history, row, epochs=1)

    history, row = _known_history_and_row()
    history[0]['train_seconds'] = '-0.09'
    assert 'epoch_1:train_seconds_invalid' in check_history(history, row, epochs=1)


def test_strict_audit_detects_missing_run_configs_and_checkpoints(tmp_path):
    """Kiểm tra chế độ strict của bộ kiểm toán báo lỗi khi thiếu checkpoint, config.yaml hoặc metadata.json."""
    for rel in ('configs', 'results/splits', 'results/baseline/logs'):
        shutil.copytree(Path(rel), tmp_path / rel)

    _, non_strict_issues, _ = collect(tmp_path, require_swin=True, strict=False)
    assert non_strict_issues == []

    _, strict_issues, _ = collect(tmp_path, require_swin=True, strict=True)
    issue_names = {item['issue'] for item in strict_issues}
    assert {'missing_checkpoint', 'missing_config', 'missing_metadata'} <= issue_names


def _build_table_fixtures(tmp_path, *, ablation_offset=0.012):
    """Dựng bộ tệp CSV kiểm toán và kết quả test mẫu để kiểm tra logic xuất bảng LaTeX."""
    audit_dir = tmp_path / 'audit'
    test_dir = tmp_path / 'final_test'
    paired_dir = tmp_path / 'paired'
    out_dir = tmp_path / 'tables'
    for d in (audit_dir, test_dir, paired_dir):
        d.mkdir(parents=True, exist_ok=True)

    write_csv(audit_dir / 'audit_issues.csv', [], ['run_id', 'evidence', 'issue'])
    per_seed, registry, summaries, test_runs, test_summaries = [], [], [], [], []
    groups = [
        ('main', 'resnet', 'src.models.resnet:build_model', '0.10', 272474, [3712, 3707, 3732]),
        ('main', 'resnet', 'src.models.resnet:build_model', '0.50', 272474, [4420, 4414, 4414]),
        ('main', 'resnet', 'src.models.resnet:build_model', '1.00', 272474, [4590, 4591, 4591]),
        ('main', 'vit', 'src.models.vit:build_model', '0.10', 274282, [2608, 2610, 2615]),
        ('main', 'vit', 'src.models.vit:build_model', '0.50', 274282, [3383, 3409, 3408]),
        ('main', 'vit', 'src.models.vit:build_model', '1.00', 274282, [3795, 3790, 3800]),
        ('ablation', 'vit', 'src.models.vit:build_model', '0.50', 268042,
         [round((c / 5000 + ablation_offset) * 5000) for c in (3383, 3409, 3408)]),
        ('extension', 'swin', 'src.models.swin:build_model', '0.10', 261824, [2450, 2460, 2455]),
        ('extension', 'swin', 'src.models.swin:build_model', '1.00', 261824, [3950, 3960, 3955]),
    ]

    for scope, arch, model_factory, ratio, params, corrects in groups:
        accs = [c / 5000 for c in corrects]
        for (seed, split_seed), correct, acc in zip([(42, 2026), (43, 2027), (44, 2028)], corrects, accs, strict=True):
            run_id = f'{scope}_{arch}_{round(float(ratio) * 100)}_s{seed}'
            sha = f'sha_{run_id}'
            per_seed.append(dict(
                run_id=run_id, scope=scope, architecture=arch, model=model_factory, ratio=ratio,
                split_seed=str(split_seed), train_seed=str(seed), split='val',
                correct=str(correct), total='5000', accuracy=str(acc), params=str(params),
                checkpoint_sha256=sha, audit_status='saved_log_consistent',
            ))
            if scope == 'main':
                registry.append(dict(
                    run_id=run_id, scope=scope, architecture=arch, ratio=ratio,
                    split_seed=str(split_seed), train_seed=str(seed),
                    checkpoint_sha256=sha, audit_status='saved_log_consistent',
                ))
                test_correct = correct * 2 - 10
                test_runs.append(dict(
                    run_id=run_id, model=model_factory, ratio=ratio,
                    split_seed=str(split_seed), train_seed=str(seed),
                    checkpoint_sha256=sha, split='test',
                    correct=str(test_correct), total='10000', accuracy=str(test_correct / 10000),
                ))
        summaries.append(dict(
            scope=scope, architecture=arch, ratio=ratio,
            reported_seeds='3', consistent_seeds='3',
            consistent_mean=str(statistics.mean(accs)), consistent_std=str(statistics.stdev(accs)),
            reported_mean=str(statistics.mean(accs)), reported_std=str(statistics.stdev(accs)),
            params=str(params), train_seconds='100.0',
        ))
        if scope == 'main':
            t_scores = [float(r['accuracy']) for r in test_runs if r['model'] == model_factory and r['ratio'] == ratio]
            test_summaries.append(dict(
                model=model_factory, ratio=ratio, split='test', n_seeds='3',
                mean_accuracy=str(statistics.mean(t_scores)), std_accuracy=str(statistics.stdev(t_scores)),
            ))

    write_csv(audit_dir / 'per_seed.csv', per_seed, list(per_seed[0]))
    write_csv(audit_dir / 'summary.csv', summaries, list(summaries[0]))
    write_csv(audit_dir / 'checkpoint_registry.csv', registry, list(registry[0]))
    write_csv(test_dir / 'selected_registry.csv', registry, list(registry[0]))
    write_csv(test_dir / 'runs.csv', test_runs, list(test_runs[0]))
    write_csv(test_dir / 'summary.csv', test_summaries, list(test_summaries[0]))
    (paired_dir / 'd50_s42_error_counts.json').write_text(
        json.dumps({'both_correct': 3300, 'vit_only_wrong': 1120, 'resnet_only_wrong': 83, 'both_wrong': 497}),
        encoding='utf-8',
    )
    demo_path = tmp_path / 'demo_resnet.json'
    demo_path.write_text(
        json.dumps({
            'label': 0, 'class_name': 'airplane',
            'probabilities': {'airplane': 0.999908, 'bird': 0.000092},
            'checkpoint_sha256': 'f0a24168f6d2228b8e0cecddae34cf1d7ea17b89f7f7a7350caa47263cdc69e8',
            'device': 'cpu',
        }),
        encoding='utf-8',
    )
    return audit_dir, test_dir, paired_dir, demo_path, out_dir


def test_table_generation_and_tampered_hash_rejection(tmp_path):
    """Kiểm tra sinh bảng LaTeX cho cả hai chiều ablation và chặn kết quả test bị sửa SHA-256."""
    audit_dir, test_dir, paired_dir, demo_path, out_dir = _build_table_fixtures(tmp_path, ablation_offset=0.012)
    generate_tables(audit_dir, test_dir, paired_dir, demo_path, out_dir)
    assert '+1,20' in (out_dir / 'paired_effects.tex').read_text(encoding='utf-8')
    assert len((out_dir / 'baseline_table.tex').read_text(encoding='utf-8').strip().splitlines()) == 3

    neg_dirs = _build_table_fixtures(tmp_path / 'neg', ablation_offset=-0.015)
    generate_tables(*neg_dirs)
    assert 'giảm trung bình -1,50' in (neg_dirs[4] / 'paired_effects.tex').read_text(encoding='utf-8')

    tampered = (test_dir / 'runs.csv').read_text(encoding='utf-8').replace('sha_main_vit_50_s42', 'tampered_sha')
    (test_dir / 'runs.csv').write_text(tampered, encoding='utf-8')
    with pytest.raises(ValueError, match='locked checkpoint'):
        check_test(audit_dir, test_dir)

    write_csv(audit_dir / 'audit_issues.csv',
              [{'run_id': 'bad', 'evidence': 'x.csv', 'issue': 'total_time'}],
              ['run_id', 'evidence', 'issue'])
    with pytest.raises(ValueError, match='issue'):
        check_validation(audit_dir)


def test_saved_evidence_and_reject_incomplete_selection():
    """Kiểm tra các bảng đã lưu và từ chối danh sách thiếu checkpoint."""
    errors_bad = preflight_baseline([dict(
        run_id='vit_10_seed43', architecture='vit', ratio='0.10',
        split_seed='2027', train_seed='43', audit_status='invalid_saved_log',
        checkpoint_path='runs/missing/best.pt', config_path='runs/missing/config.yaml',
        checkpoint_sha256='deadbeef',
    )])
    assert any('18 locked' in e for e in errors_bad)

    check_validation(OUTPUT)
    check_test(OUTPUT, Path('results/final_test'))

    _, issues, registry = collect(Path('.'), require_swin=True, strict=False)
    assert issues == [] and len(registry) == 27


def test_saved_evidence_passes_strict_audit_and_test_preflights():
    """Đối chiếu checkpoint với registry và kiểm tra điều kiện đánh giá."""
    if not Path('runs/week2/resnet_d100_s42/best.pt').is_file():
        pytest.skip('Extract weights.zip to check saved checkpoints')

    _, issues, registry = collect(Path('.'), require_swin=True, strict=True)
    assert issues == []
    assert len(registry) == 27

    selected_main = [r for r in load_runs(OUTPUT / 'checkpoint_registry.csv') if r['scope'] == 'main']
    assert preflight_baseline(selected_main) == []
    assert len(preflight_extension()) == 36


def test_all_locked_extension_and_fixed_updates_configs_and_registry_merge(tmp_path):
    """Kiểm tra tính nhất quán của 36 YAML mở rộng, 6 YAML Fixed Updates, phép gộp registry và công thức RQ4."""
    specs = build_run_specs(seeds=(42, 43, 44), milestone='AB')
    assert len(specs) == 36
    for spec in specs:
        assert spec.config_path.is_file()
        cfg = yaml.safe_load(spec.config_path.read_text(encoding='utf-8'))
        assert cfg['seed'] == spec.train_seed and cfg['data']['split_seed'] == spec.split_seed
        assert cfg['data']['ratio'] == spec.ratio and cfg['training']['epochs'] == 100
        model = factory(cfg['model']['factory'])(cfg)
        assert count_parameters(model) == EXPECTED_PARAMS[(spec.dataset, spec.architecture)]

    fixed_specs = build_fixed_updates_specs()
    assert len(fixed_specs) == 6
    for fspec in fixed_specs:
        assert fspec.config_path.is_file()
        fcfg = yaml.safe_load(fspec.config_path.read_text(encoding='utf-8'))
        assert fcfg['training']['max_steps'] == 17600 and fcfg['training']['eval_every_steps'] == 176
    assert EXPECTED_PASSES_COMPLETED_17600 == 488 and EXPECTED_SAMPLES_SEEN_17600 == 2_200_096

    baseline_rows, fixed_rows = [], []
    for seed in (42, 43, 44):
        for arch, c10, cfx, c50 in (('resnet', 3700, 3900, 4400), ('vit', 2600, 2900, 3400)):
            sha = f'manifest_{seed}'
            baseline_rows.append(dict(
                dataset='cifar10', split='val', architecture=arch, ratio='0.10',
                split_seed=seed + 1984, train_seed=seed, manifest_sha256=sha, correct=c10, best_epoch=80,
            ))
            baseline_rows.append(dict(
                dataset='cifar10', split='val', architecture=arch, ratio='0.50',
                split_seed=seed + 1984, train_seed=seed, manifest_sha256=sha, correct=c50, best_epoch=90,
            ))
            fixed_rows.append(dict(
                architecture=arch, train_seed=seed, manifest_sha256=sha,
                correct=cfx, best_epoch=50, best_global_step=8800,
            ))
    _, agg = compute_rq4_comparison(fixed_rows, baseline_rows)
    assert agg['resnet']['gain_from_updates_mean_pp'] == 4.0
    assert agg['vit']['gain_from_updates_mean_pp'] == 6.0

    (tmp_path / 'results/baseline').mkdir(parents=True)
    shutil.copy2(OUTPUT / 'per_seed.csv', tmp_path / 'results/baseline/per_seed.csv')
    reg_dir = tmp_path / 'results/extension/registry'
    reg_dir.mkdir(parents=True)
    c10_digests = {
        2026 + i: manifest_digest(json.loads(Path(f'results/splits/split_seed{2026 + i}_manifest.json').read_text(encoding='utf-8')))
        for i in range(3)
    }
    c100_digests = {
        2026 + i: manifest_digest(json.loads(Path(f'results/splits/cifar100/split_seed{2026 + i}_manifest.json').read_text(encoding='utf-8')))
        for i in range(3)
    }
    for seed in (42, 43, 44):
        rows = []
        for spec in build_run_specs(seeds=(seed,), milestone='A'):
            digest = c10_digests[spec.split_seed] if spec.dataset == 'cifar10' else c100_digests[spec.split_seed]
            rows.append({
                'run_id': spec.run_id, 'milestone': spec.milestone, 'dataset': spec.dataset,
                'architecture': spec.architecture, 'model': f'src.models.{spec.architecture}:build_model',
                'ratio': spec.ratio, 'split': 'val', 'split_seed': spec.split_seed,
                'train_seed': spec.train_seed, 'params': EXPECTED_PARAMS[(spec.dataset, spec.architecture)],
                'manifest_path': 'manifest.json', 'manifest_sha256': digest,
                'config_path': f'runs/extension/{spec.run_id}/config.yaml',
                'checkpoint_path': f'runs/extension/{spec.run_id}/best.pt',
                'checkpoint_sha256': 'a' * 64, 'last_checkpoint_sha256': 'b' * 64,
                'metrics_path': f'runs/extension/{spec.run_id}/metrics.csv', 'metrics_sha256': 'c' * 64,
                'predictions_path': '', 'predictions_sha256': '', 'commit': 'abc', 'source_sha256': 'd' * 64,
                'best_epoch': 90, 'correct': 3000, 'total': 5000, 'accuracy': 0.6,
                'global_step': 3600, 'train_seconds_total': 100.0, 'device': 'cuda', 'gpu': '',
                'python': '3.13', 'torch': '2.11', 'status': 'verified_val', 'evaluated_utc': '2026-12-10',
            })
        write_csv(reg_dir / f'seed{seed}_runs.csv', rows, list(rows[0]))

    _, rq1_path = merge_registries(root=tmp_path)
    with rq1_path.open(encoding='utf-8', newline='') as stream:
        rq1_rows = list(csv.DictReader(stream))
    assert len(rq1_rows) == 45
    assert len(paired_effects(rq1_rows)) >= 6

    cfg_tmp = tmp_path / 'cfg_check'
    shutil.copytree('configs/extension', cfg_tmp / 'configs/extension')
    init_configs(root=cfg_tmp)
    (cfg_tmp / 'runs/extension/cifar10_vit_conv_10_seed44').mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match='missing required files'):
        collect_seed(44, milestone='A', device='cpu', root=cfg_tmp)


def test_release_archives_and_run_evidence():
    """Đối chiếu tệp đã giải nén nếu có và bảo đảm mã nguồn vẫn chứa đủ log."""
    manifest = json.loads(Path('results/artifacts.json').read_text(encoding='utf-8'))
    expected = {'weights.zip': 138, 'predictions-val.zip': 42,
                'predictions-test.zip': 36, 'baseline-paired.zip': 3}
    archives = manifest['archives']
    assert archives.keys() == expected.keys()
    readme = Path('README.md').read_text(encoding='utf-8')
    released = set()
    for name, count in expected.items():
        assert f"/releases/download/{manifest['tag']}/{name}" in readme
        assert len(bytes.fromhex(archives[name]['sha256'])) == 32
        files = archives[name]['files']
        assert len(files) == count and released.isdisjoint(files)
        released.update(files)
        installed = {path for path in files if Path(path).exists()}
        assert not installed or installed == files.keys(), f'Incomplete archive: {name}'
        for path, digest in files.items():
            assert len(bytes.fromhex(digest)) == 32
            if path in installed:
                with open(path, 'rb') as stream:
                    assert hashlib.file_digest(stream, 'sha256').hexdigest() == digest, path

    if not Path('.git').exists():
        return
    tracked = set(
        subprocess.check_output(['git', 'ls-files', 'runs/', 'results/'], text=True, encoding='utf-8').splitlines()
    )
    assert tracked.isdisjoint(released)
    run_dirs = {p.removesuffix('/metrics.csv') for p in tracked
                if p.startswith('runs/') and p.endswith('/metrics.csv')}
    assert len(run_dirs) == 69
    assert set(archives['weights.zip']['files']) == {
        f'{run}/{ckpt}.pt' for run in run_dirs for ckpt in ('best', 'last')
    }
    for run_dir in run_dirs:
        for required in ('config.yaml', 'metadata.json', 'metrics.csv'):
            assert f'{run_dir}/{required}' in tracked, f'Untracked {run_dir}/{required}'
        assert any(
            p.startswith(f'{run_dir}/tensorboard/events.out.tfevents.') for p in tracked
        ), f'Untracked TensorBoard log in {run_dir}'
