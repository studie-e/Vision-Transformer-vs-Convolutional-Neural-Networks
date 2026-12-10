# Người phụ trách: Minh (kiểm thử cấu hình mở rộng, quy ước run_id, registry và checksum).
"""Unit tests for locked CIFAR-100 / ViT-Conv configs and extension registry tooling."""

import csv
import json
from pathlib import Path
import shutil

import pytest
import torch
import yaml

from scripts.extension_registry import (
    EXPECTED_PARAMS,
    build_run_specs,
    collect_seed,
    init_configs,
    merge_registries,
)
from scripts.rq1_effects import paired_effects
from src.data import manifest_digest
from src.models.resnet import build_model as build_resnet, count_parameters
from src.train import factory


def test_resnet_cifar100_locked_template_params_and_forward():
    cfg = yaml.safe_load(Path('configs/extension/resnet_cifar100.yaml').read_text(encoding='utf-8'))
    assert cfg['model']['factory'] == 'src.models.resnet:build_model'
    assert cfg['data']['dataset'] == 'cifar100'
    assert cfg['data']['splits_dir'] == 'results/splits/cifar100'
    assert cfg['data']['ratio'] == '0.10'
    assert cfg['training'] == {
        'epochs': 100,
        'optimizer': 'sgd',
        'lr': 0.05,
        'momentum': 0.9,
        'weight_decay': 0.0005,
    }
    model = build_resnet(cfg)
    assert count_parameters(model) == 278324
    logits = model(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 100)


def test_all_36_extension_configs_are_locked_and_consistent():
    specs = build_run_specs(seeds=(42, 43, 44), milestone='AB')
    assert len(specs) == 36
    assert sum(s.milestone == 'A' for s in specs) == 27
    assert sum(s.milestone == 'B' for s in specs) == 9

    for spec in specs:
        assert spec.config_path.is_file(), f'Missing config: {spec.config_path}'
        raw = spec.config_path.read_text(encoding='utf-8')
        assert f'run_id): {spec.run_id}' in raw
        cfg = yaml.safe_load(raw)
        assert cfg['seed'] == spec.train_seed
        assert cfg['data']['split_seed'] == spec.split_seed
        assert cfg['data']['dataset'] == spec.dataset
        assert isinstance(cfg['data']['ratio'], str)
        assert cfg['data']['ratio'] == spec.ratio
        assert cfg['data']['batch_size'] == 128
        assert cfg['training']['epochs'] == 100
        expected_splits = 'results/splits' if spec.dataset == 'cifar10' else 'results/splits/cifar100'
        assert cfg['data']['splits_dir'] == expected_splits

        model = factory(cfg['model']['factory'])(cfg)
        assert count_parameters(model) == EXPECTED_PARAMS[(spec.dataset, spec.architecture)]


def test_merge_produces_valid_rq1_input_schema_compatible_with_hien_script(tmp_path):
    shutil.copytree('results/hien_week4', tmp_path / 'results/hien_week4')
    registry_dir = tmp_path / 'results/extension/registry'
    registry_dir.mkdir(parents=True)

    # Synthetic 3-seed Milestone A validation rows matching committed manifests.
    c10_digests = {
        2026 + i: manifest_digest(json.loads(Path(f'results/splits/split_seed{2026 + i}_manifest.json').read_text()))
        for i in range(3)
    }
    c100_digests = {
        2026 + i: manifest_digest(
            json.loads(Path(f'results/splits/cifar100/split_seed{2026 + i}_manifest.json').read_text())
        )
        for i in range(3)
    }

    for seed in (42, 43, 44):
        split_seed = seed + 1984
        rows = []
        for spec in build_run_specs(seeds=(seed,), milestone='A'):
            digest = c10_digests[split_seed] if spec.dataset == 'cifar10' else c100_digests[split_seed]
            correct = 2700 if spec.pct == 10 else (3500 if spec.pct == 50 else 3900)
            rows.append({
                'run_id': spec.run_id,
                'milestone': spec.milestone,
                'dataset': spec.dataset,
                'architecture': spec.architecture,
                'model': f'src.models.{spec.architecture}:build_model',
                'ratio': spec.ratio,
                'split': 'val',
                'split_seed': spec.split_seed,
                'train_seed': spec.train_seed,
                'params': EXPECTED_PARAMS[(spec.dataset, spec.architecture)],
                'manifest_path': f'{spec.dataset}/manifest.json',
                'manifest_sha256': digest,
                'config_path': f'runs/extension/{spec.run_id}/config.yaml',
                'checkpoint_path': f'runs/extension/{spec.run_id}/best.pt',
                'checkpoint_sha256': 'a' * 64,
                'last_checkpoint_sha256': 'b' * 64,
                'metrics_path': f'runs/extension/{spec.run_id}/metrics.csv',
                'metrics_sha256': 'c' * 64,
                'predictions_path': f'runs/extension/{spec.run_id}/predictions_val.json',
                'predictions_sha256': 'd' * 64,
                'commit': 'deadbeef',
                'source_sha256': 'e' * 64,
                'best_epoch': 90,
                'correct': correct,
                'total': 5000,
                'accuracy': correct / 5000.0,
                'global_step': 3600,
                'train_seconds_total': 100.0,
                'device': 'cuda',
                'gpu': '',
                'python': '3.13.7',
                'torch': '2.11.0+cu128',
                'status': 'verified_val',
                'evaluated_utc': '2026-12-10T00:00:00+00:00',
            })
        fieldnames = list(rows[0])
        with (registry_dir / f'seed{seed}_runs.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    reg_path, rq1_path = merge_registries(root=tmp_path)
    assert reg_path.is_file() and rq1_path.is_file()
    with rq1_path.open(encoding='utf-8', newline='') as f:
        rq1_rows = list(csv.DictReader(f))
    # 18 locked CIFAR-10 baselines + 27 Milestone A runs = 45 validation rows
    assert len(rq1_rows) == 45
    effects = paired_effects(rq1_rows)
    assert {(e['dataset'], e['metric']) for e in effects} >= {
        ('cifar10', 'delta_0.10'), ('cifar10', 'delta_1.00'), ('cifar10', 'interaction'),
        ('cifar100', 'delta_0.10'), ('cifar100', 'delta_1.00'), ('cifar100', 'interaction'),
    }


def test_collect_seed_rejects_missing_or_incomplete_run_dir(tmp_path):
    shutil.copytree('configs/extension', tmp_path / 'configs/extension')
    init_configs(root=tmp_path)
    run_dir = tmp_path / 'runs/extension/cifar10_vit_conv_10_seed44'
    run_dir.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match='missing required files'):
        collect_seed(44, milestone='A', device='cpu', root=tmp_path)
