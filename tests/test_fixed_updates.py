# Người phụ trách: Minh (kiểm thử trainer Fixed Updates theo bước, lịch LR, ranh giới 175/176/177 và resume).
"""Unit tests for step-based Fixed Updates training (RQ4) and Milestone C tooling."""

import csv
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from scripts.fixed_updates_rq4 import (
    EXPECTED_PASSES_COMPLETED_17600,
    EXPECTED_SAMPLES_SEEN_17600,
    build_fixed_updates_specs,
    compute_rq4_comparison,
)
from scripts.reproduce_week4 import load_runs
from src.checkpoint import load_checkpoint
from src.models.resnet import count_parameters
from src.train import factory, fit, seed_everything

torch.set_num_threads(1)


def _tiny_loaders(batch_size=4):
    g = torch.Generator().manual_seed(321)
    # 10 samples / batch_size=4 => batches 4, 4, 2 (3 steps/pass; 176 is NOT divisible by 3).
    ds = TensorDataset(torch.randn(10, 4, generator=g), torch.arange(10) % 2)
    return (
        DataLoader(ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(17)),
        DataLoader(ds, batch_size=5, generator=torch.Generator().manual_seed(18)),
    )


def _tiny_model():
    seed_everything(17)
    return nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.3), nn.Linear(8, 2))


def test_fixed_updates_boundaries_175_176_177_and_lr_schedule(tmp_path):
    cfg_175 = {
        'seed': 17,
        'training': {
            'max_steps': 17600,
            'eval_every_steps': 176,
            'optimizer': 'sgd',
            'lr': 0.05,
            'momentum': 0.9,
            'weight_decay': 0.0,
        },
    }
    fit(_tiny_model(), *_tiny_loaders(), cfg_175, tmp_path / 's175', device='cpu', stop_after_step=175)
    st175 = load_checkpoint(tmp_path / 's175' / 'last.pt')
    assert st175['global_step'] == 175
    assert len(st175['history']) == 0
    assert not (tmp_path / 's175' / 'best.pt').exists()
    assert st175['scheduler']['last_epoch'] == 0
    # 175 = 58 passes * 10 + 4 = 584 samples seen
    assert st175['step_state']['passes_completed'] == 58
    assert st175['step_state']['samples_seen'] == 584

    fit(_tiny_model(), *_tiny_loaders(), cfg_175, tmp_path / 's176', device='cpu', stop_after_step=176)
    st176 = load_checkpoint(tmp_path / 's176' / 'last.pt')
    assert st176['global_step'] == 176
    assert len(st176['history']) == 1
    assert st176['history'][0]['global_step'] == 176
    assert st176['history'][0]['eval_index'] == 1
    assert st176['history'][0]['lr'] == pytest.approx(0.05, rel=0, abs=1e-12)
    assert st176['history'][0]['interval_samples'] == 588
    assert st176['history'][0]['interval_steps'] == 176
    assert (tmp_path / 's176' / 'best.pt').exists()
    # Scheduler stepped once after eval 1 => next LR equals 50%-baseline epoch-2 LR
    baseline_resnet_rows = load_runs(Path('results/team_week2/resnet_50_metrics.csv'))
    assert st176['scheduler']['_last_lr'][0] == pytest.approx(float(baseline_resnet_rows[1]['lr']), rel=0, abs=1e-12)
    assert st176['step_state']['passes_completed'] == 58
    assert st176['step_state']['samples_seen'] == 588

    fit(_tiny_model(), *_tiny_loaders(), cfg_175, tmp_path / 's177', device='cpu', stop_after_step=177)
    st177 = load_checkpoint(tmp_path / 's177' / 'last.pt')
    assert st177['global_step'] == 177
    assert len(st177['history']) == 1
    assert st177['scheduler']['_last_lr'][0] == pytest.approx(float(baseline_resnet_rows[1]['lr']), rel=0, abs=1e-12)
    # Step 177 finishes pass 59 (batch of 2 samples) => 59 * 10 = 590 samples seen
    assert st177['step_state']['passes_completed'] == 59
    assert st177['step_state']['samples_seen'] == 590


@pytest.mark.parametrize('arch,lr_csv', [
    ('sgd', Path('results/team_week2/resnet_50_metrics.csv')),
    ('adamw', Path('results/team_week2/vit_50_metrics.csv')),
])
def test_fixed_updates_lr_matches_baseline_50_schedule_across_all_100_evals(tmp_path, arch, lr_csv):
    train_cfg = (
        {'max_steps': 200, 'eval_every_steps': 2, 'optimizer': 'sgd', 'lr': 0.05, 'momentum': 0.9, 'weight_decay': 0.0005}
        if arch == 'sgd' else
        {'max_steps': 200, 'eval_every_steps': 2, 'optimizer': 'adamw', 'lr': 0.0003, 'weight_decay': 0.05}
    )
    history = fit(_tiny_model(), *_tiny_loaders(), {'seed': 17, 'training': train_cfg}, tmp_path / arch, device='cpu')
    assert len(history) == 100
    expected_lrs = [float(r['lr']) for r in load_runs(lr_csv)]
    actual_lrs = [float(h['lr']) for h in history]
    assert len(actual_lrs) == len(expected_lrs) == 100
    for a, e in zip(actual_lrs, expected_lrs, strict=True):
        assert a == pytest.approx(e, rel=0, abs=1e-12)


@pytest.mark.parametrize('stop_step', [175, 176, 177])
def test_fixed_updates_resume_mid_epoch_and_boundary_matches_uninterrupted(tmp_path, stop_step):
    cfg = {
        'seed': 17,
        'training': {
            'max_steps': 352,
            'eval_every_steps': 176,
            'optimizer': 'adamw',
            'lr': 0.0003,
            'weight_decay': 0.05,
        },
    }
    full = _tiny_model()
    fit(full, *_tiny_loaders(), cfg, tmp_path / 'full', device='cpu')

    part = _tiny_model()
    fit(part, *_tiny_loaders(), cfg, tmp_path / f'res_{stop_step}', device='cpu', stop_after_step=stop_step)
    resumed = _tiny_model()
    fit(
        resumed,
        *_tiny_loaders(),
        cfg,
        tmp_path / f'res_{stop_step}',
        device='cpu',
        resume=tmp_path / f'res_{stop_step}' / 'last.pt',
    )

    for key, value in full.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)

    a = load_checkpoint(tmp_path / 'full' / 'last.pt')
    b = load_checkpoint(tmp_path / f'res_{stop_step}' / 'last.pt')
    assert a['global_step'] == b['global_step'] == 352
    assert a['scheduler'] == b['scheduler']
    assert a['best_val_accuracy'] == b['best_val_accuracy']
    assert a['best_epoch'] == b['best_epoch']
    assert a['step_state']['passes_completed'] == b['step_state']['passes_completed']
    assert a['step_state']['samples_seen'] == b['step_state']['samples_seen']
    rows_a = list(csv.DictReader((tmp_path / 'full' / 'metrics.csv').open(encoding='utf-8')))
    rows_b = list(csv.DictReader((tmp_path / f'res_{stop_step}' / 'metrics.csv').open(encoding='utf-8')))
    assert len(rows_a) == len(rows_b) == 2
    assert [int(r['global_step']) for r in rows_b] == [176, 352]


def test_fixed_updates_configs_and_rq4_comparison_math():
    specs = build_fixed_updates_specs()
    assert len(specs) == 6
    for spec in specs:
        assert spec.config_path.is_file(), f'Missing locked config {spec.config_path}'
        cfg = yaml.safe_load(spec.config_path.read_text(encoding='utf-8'))
        assert cfg['seed'] == spec.train_seed
        assert cfg['data']['dataset'] == 'cifar10'
        assert cfg['data']['split_seed'] == spec.split_seed
        assert cfg['data']['ratio'] == '0.10'
        assert cfg['data']['batch_size'] == 128
        assert cfg['training']['max_steps'] == 17600
        assert cfg['training']['eval_every_steps'] == 176
        model = factory(cfg['model']['factory'])(cfg)
        expected = 272474 if spec.architecture == 'resnet' else 274282
        assert count_parameters(model) == expected

    # Verify sample calculation: 488 * 4500 + 32 * 128 = 2,200,096
    assert EXPECTED_PASSES_COMPLETED_17600 == 488
    assert EXPECTED_SAMPLES_SEEN_17600 == 2200096

    baseline_rows = []
    fixed_rows = []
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
    comp_rows, agg = compute_rq4_comparison(fixed_rows, baseline_rows)
    assert len(comp_rows) == 8
    assert agg['resnet']['gain_from_updates_mean_pp'] == 4.0
    assert agg['resnet']['remaining_data_gap_mean_pp'] == 10.0
    assert agg['vit']['gain_from_updates_mean_pp'] == 6.0
    assert agg['vit']['remaining_data_gap_mean_pp'] == 10.0
