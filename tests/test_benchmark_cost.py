# Người phụ trách: Minh (kiểm thử công cụ đo chi phí tính toán RQ3).
"""Unit tests for scripts/benchmark_cost.py."""

import csv
import json
from pathlib import Path

import pytest
import yaml

from scripts.benchmark_cost import (
    BENCHMARK_CSV_FIELDS,
    DEFAULT_TARGETS,
    count_model_flops,
    run_cost_benchmark,
)
from src.models.resnet import count_parameters
from src.train import factory


def test_count_model_flops_matches_known_values_for_all_six_configs():
    results = {}
    for dataset, arch, cfg_path in DEFAULT_TARGETS:
        cfg = yaml.safe_load(Path(cfg_path).read_text(encoding='utf-8'))
        model = factory(cfg['model']['factory'])(cfg)
        params = count_parameters(model)
        flop_info = count_model_flops(model, architecture=arch)
        assert flop_info['flops'] > 0
        assert flop_info['macs'] == flop_info['flops'] // 2
        assert flop_info['uncounted_ops']
        results[(dataset, arch)] = (params, flop_info['flops'], flop_info['macs'])

    assert results[('cifar10', 'resnet')] == (272474, 81626368, 40813184)
    assert results[('cifar10', 'vit')] == (274282, 40627584, 20313792)
    assert results[('cifar10', 'vit_conv')] == (280218, 42421632, 21210816)
    assert results[('cifar100', 'resnet')] == (278324, 81637888, 40818944)
    assert results[('cifar100', 'vit')] == (283012, 40644864, 20322432)
    assert results[('cifar100', 'vit_conv')] == (288948, 42438912, 21219456)


def test_run_cost_benchmark_cpu_smoke_writes_valid_csv_and_json(tmp_path):
    cifar100_targets = tuple(t for t in DEFAULT_TARGETS if t[0] == 'cifar100')
    report = run_cost_benchmark(
        device='cpu',
        warmup_iters=1,
        measure_iters=3,
        seed=43,
        out_dir=tmp_path,
        targets=cifar100_targets,
    )
    csv_path = tmp_path / 'cost_benchmark.csv'
    json_path = tmp_path / 'cost_benchmark.json'
    assert csv_path.is_file()
    assert json_path.is_file()

    csv_text = csv_path.read_text(encoding='utf-8')
    json_text = json_path.read_text(encoding='utf-8')
    assert '5080' not in csv_text
    assert '5080' not in json_text

    with csv_path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == BENCHMARK_CSV_FIELDS
        rows = list(reader)
    assert len(rows) == 9
    for row in rows:
        mean_ms = float(row['latency_ms_mean'])
        batch = int(row['batch_size'])
        thr = float(row['throughput_img_s'])
        assert mean_ms > 0.0
        assert thr == pytest.approx(batch * 1000.0 / mean_ms, rel=1e-2)

    parsed = json.loads(json_text)
    assert parsed['summary_by_model']['cifar100_vit_conv']['params_delta_pct_vs_vit'] == 2.1
    assert parsed['summary_by_model']['cifar100_vit_conv']['macs_delta_pct_vs_vit'] == 4.41
    assert len(parsed['rows']) == len(report['rows']) == 9
