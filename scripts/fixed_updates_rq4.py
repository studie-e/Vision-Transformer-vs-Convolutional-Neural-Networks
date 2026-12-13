# Người phụ trách: Minh (cấu hình, kiểm toán, thu thập và phân tích Mốc C Fixed Updates cho RQ4).
"""Manage locked CIFAR-10 Milestone C Fixed Updates (17,600 steps) configs, training, audit, and RQ4 analysis."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import yaml

from scripts.extension_registry import EXPECTED_PARAMS, manifest_path_for, sha256_file
from scripts.reproduce_week4 import load_runs, write_csv
from src.checkpoint import load_checkpoint
from src.data import load_manifest, manifest_digest, splits_directory
from src.evaluate import evaluate_checkpoint

FIXED_UPDATES_CONFIG_DIR = Path('configs/extension/fixed_updates')
FIXED_UPDATES_RUNS_DIR = Path('runs/extension/fixed_updates')
FIXED_UPDATES_OUT_DIR = Path('results/extension/fixed_updates')
PREDICTIONS_DELIVERY_DIR = Path('results/extension/predictions')

FIXED_MAX_STEPS = 17600
FIXED_EVAL_EVERY_STEPS = 176
EXPECTED_NUM_EVALS = 100
EXPECTED_PASSES_COMPLETED_17600 = 488
EXPECTED_SAMPLES_SEEN_17600 = 488 * 4500 + 32 * 128  # 2,200,096
BASELINE_50_SAMPLES_17600 = 100 * 22500  # 2,250,000

OWNER_NOTES = {
    'resnet': 'Minh',
    'vit': 'Lan Anh (mô hình ViT gốc); Minh phụ trách trainer Fixed Updates và thực thi Mốc C',
}

FIXED_UPDATES_RUN_FIELDS = [
    'run_id', 'milestone', 'dataset', 'architecture', 'model', 'ratio',
    'split', 'split_seed', 'train_seed', 'params', 'manifest_path',
    'manifest_sha256', 'config_path', 'checkpoint_path', 'checkpoint_sha256',
    'last_checkpoint_sha256', 'metrics_path', 'metrics_sha256',
    'predictions_path', 'predictions_sha256', 'commit', 'source_sha256',
    'best_epoch', 'best_global_step', 'correct', 'total', 'accuracy',
    'global_step', 'max_steps', 'eval_every_steps', 'passes_completed',
    'samples_seen', 'lr_parity_max_abs_diff', 'train_seconds_total',
    'device', 'python', 'torch', 'status', 'evaluated_utc',
]


@dataclass(frozen=True)
class FixedUpdatesSpec:
    run_id: str
    architecture: str
    train_seed: int
    split_seed: int
    config_path: Path
    run_dir: Path


def build_fixed_updates_specs(
    seeds: tuple[int, ...] = (42, 43, 44),
    architectures: tuple[str, ...] = ('resnet', 'vit'),
    *,
    config_dir: Path = FIXED_UPDATES_CONFIG_DIR,
    runs_dir: Path = FIXED_UPDATES_RUNS_DIR,
) -> list[FixedUpdatesSpec]:
    """Return the 6 canonical Milestone C CIFAR-10 10% Fixed Updates run specs."""
    specs: list[FixedUpdatesSpec] = []
    for arch in architectures:
        if arch not in ('resnet', 'vit'):
            raise ValueError(f'Unsupported Milestone C architecture: {arch}')
        for seed in seeds:
            if seed not in (42, 43, 44):
                raise ValueError(f'Unsupported train seed: {seed}')
            run_id = f'cifar10_{arch}_10_fixed17600_seed{seed}'
            specs.append(FixedUpdatesSpec(
                run_id=run_id,
                architecture=arch,
                train_seed=seed,
                split_seed=seed + 1984,
                config_path=config_dir / f'{run_id}.yaml',
                run_dir=runs_dir / run_id,
            ))
    return specs


def build_fixed_updates_config(spec: FixedUpdatesSpec) -> dict:
    """Construct locked CIFAR-10 10% Fixed Updates config matching the 50% baseline hyperparameters."""
    if spec.architecture == 'resnet':
        model_cfg = {
            'factory': 'src.models.resnet:build_model',
            'kwargs': {'width': 16, 'blocks_per_stage': 3, 'num_classes': 10},
        }
        train_cfg = {
            'max_steps': FIXED_MAX_STEPS,
            'eval_every_steps': FIXED_EVAL_EVERY_STEPS,
            'optimizer': 'sgd',
            'lr': 0.05,
            'momentum': 0.9,
            'weight_decay': 0.0005,
        }
    else:
        model_cfg = {
            'factory': 'src.models.vit:build_model',
            'kwargs': {
                'image_size': 32,
                'patch_size': 4,
                'embed_dim': 96,
                'depth': 4,
                'num_heads': 4,
                'mlp_ratio': 1.5,
                'num_classes': 10,
                'dropout': 0.1,
                'use_pos_embed': True,
            },
        }
        train_cfg = {
            'max_steps': FIXED_MAX_STEPS,
            'eval_every_steps': FIXED_EVAL_EVERY_STEPS,
            'optimizer': 'adamw',
            'lr': 0.0003,
            'weight_decay': 0.05,
        }

    return {
        'seed': spec.train_seed,
        'model': model_cfg,
        'data': {
            'factory': 'src.data:build_loaders',
            'dataset': 'cifar10',
            'root': 'data',
            'download': False,
            'split_seed': spec.split_seed,
            'ratio': '0.10',
            'batch_size': 128,
            'splits_dir': 'results/splits',
        },
        'training': train_cfg,
    }


def init_configs(root: Path = Path('.')) -> list[Path]:
    """Generate the 6 locked Milestone C YAML configs under configs/extension/fixed_updates/."""
    out_dir = root / FIXED_UPDATES_CONFIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for spec in build_fixed_updates_specs():
        cfg = build_fixed_updates_config(spec)
        header = (
            f"# Người phụ trách: {OWNER_NOTES[spec.architecture]}.\n"
            f"# Mốc C (RQ4 Fixed Updates): CIFAR-10 10% kéo dài 17.600 bước (eval mỗi 176 bước), seed {spec.train_seed}/split {spec.split_seed}.\n"
            f"# Mã định danh lượt chạy (run_id): {spec.run_id}\n"
        )
        target = root / spec.config_path
        target.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')
        written.append(target)
    return written


def inspect_completed_fixed_run(spec: FixedUpdatesSpec, root: Path = Path('.')) -> tuple[dict, dict] | None:
    """Return (last_state, config) if run_dir finished all 17,600 steps, else None."""
    run_dir = root / spec.run_dir
    last_path = run_dir / 'last.pt'
    if not last_path.is_file():
        return None
    expected_cfg = yaml.safe_load((root / spec.config_path).read_text(encoding='utf-8'))
    last = load_checkpoint(last_path)
    if last.get('config') != expected_cfg:
        raise ValueError(f'{run_dir}: checkpoint config differs from {spec.config_path}')
    manifest = load_manifest(spec.split_seed, splits_directory('cifar10'))
    if last.get('manifest_sha256') != manifest_digest(manifest):
        raise ValueError(f'{run_dir}: checkpoint manifest differs from CIFAR-10 split {spec.split_seed}')
    if int(last['global_step']) == int(expected_cfg['training']['max_steps']):
        return last, expected_cfg
    return None


def train_fixed_updates(
    device: str = 'cuda',
    max_workers: int = 6,
    root: Path = Path('.'),
) -> None:
    """Run or resume all 6 locked Milestone C CIFAR-10 runs concurrently up to max_workers."""
    specs = build_fixed_updates_specs()
    pending: list[FixedUpdatesSpec] = []
    for spec in specs:
        if not (root / spec.config_path).is_file():
            raise FileNotFoundError(f'Missing locked config: {spec.config_path}. Run --stage init-configs first.')
        done = inspect_completed_fixed_run(spec, root=root)
        if done is not None:
            last, _ = done
            print(
                f"[COMPLETE] {spec.run_id} (step {last['global_step']}, best={last['best_val_accuracy']:.4f} @ eval {last['best_epoch']})",
                flush=True,
            )
        else:
            pending.append(spec)

    if not pending:
        return

    log_dir = root / 'tmp/fixed_updates_logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    active: list[dict] = []
    completed: list[str] = []
    failed: list[tuple[str, int, Path]] = []
    started_all = time.monotonic()

    try:
        while pending or active:
            while pending and len(active) < max_workers and not failed:
                spec = pending.pop(0)
                cmd = [
                    sys.executable, '-X', 'utf8', '-m', 'src.train',
                    '--config', spec.config_path.as_posix(),
                    '--run-dir', spec.run_dir.as_posix(),
                    '--device', device,
                ]
                last_path = root / spec.run_dir / 'last.pt'
                mode = 'RESUME' if last_path.is_file() else 'START'
                if last_path.is_file():
                    cmd.extend(['--resume', last_path.as_posix()])
                log_path = log_dir / f'{spec.run_id}.log'
                handle = log_path.open('a', encoding='utf-8')
                proc = subprocess.Popen(cmd, cwd=root, stdout=handle, stderr=subprocess.STDOUT)
                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] [{mode}] {spec.run_id} (active={len(active) + 1}, queued={len(pending)})",
                    flush=True,
                )
                active.append({
                    'spec': spec,
                    'proc': proc,
                    'handle': handle,
                    'log_path': log_path,
                    'started': time.monotonic(),
                })

            time.sleep(2)
            still_active = []
            for item in active:
                rc = item['proc'].poll()
                if rc is None:
                    still_active.append(item)
                    continue
                item['handle'].close()
                elapsed_min = (time.monotonic() - item['started']) / 60.0
                rid = item['spec'].run_id
                if rc == 0:
                    completed.append(rid)
                    print(
                        f"[{datetime.now().strftime('%H:%M:%S')}] [DONE] {rid} in {elapsed_min:.2f}m ({len(completed)}/{len(completed) + len(pending) + len(still_active) + len(failed)})",
                        flush=True,
                    )
                else:
                    failed.append((rid, rc, item['log_path']))
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] [FAIL] {rid} rc={rc} after {elapsed_min:.2f}m", flush=True)
            active = still_active
            if failed and not active:
                break
    finally:
        for item in active:
            if item['proc'].poll() is None:
                item['proc'].terminate()
            item['handle'].close()

    if failed:
        for rid, rc, lp in failed:
            print(f'=== TAIL OF FAILED LOG {rid} (rc={rc}) ===', flush=True)
            for line in lp.read_text(encoding='utf-8', errors='replace').splitlines()[-30:]:
                print(line, flush=True)
        raise RuntimeError(f'{len(failed)} Fixed Updates runs failed')

    total_min = (time.monotonic() - started_all) / 60.0
    print(f'All {len(completed)} Fixed Updates runs finished cleanly in {total_min:.2f}m.', flush=True)


def compute_rq4_comparison(
    fixed_rows: list[dict],
    baseline_rows: list[dict],
) -> tuple[list[dict], dict]:
    """Compute paired per-seed and 3-seed mean +/- sample SD RQ4 comparisons vs 10% (3.6k) and 50% (17.6k)."""
    base_map = {
        (r['architecture'], f"{float(r['ratio']):.2f}", int(r['train_seed'])): r
        for r in baseline_rows
        if r.get('dataset') == 'cifar10' and r.get('split') == 'val'
    }
    fixed_map = {
        (r['architecture'], int(r['train_seed'])): r
        for r in fixed_rows
    }

    comparison_rows: list[dict] = []
    aggregates: dict[str, dict] = {}
    for arch in ('resnet', 'vit'):
        seed_rows = []
        for seed in (42, 43, 44):
            b10 = base_map[(arch, '0.10', seed)]
            b50 = base_map[(arch, '0.50', seed)]
            fx = fixed_map[(arch, seed)]
            if not (b10['manifest_sha256'] == b50['manifest_sha256'] == fx['manifest_sha256']):
                raise ValueError(f'Manifest mismatch for {arch} seed {seed}')

            acc10 = int(b10['correct']) * 100.0 / 5000.0
            acc_fix = int(fx['correct']) * 100.0 / 5000.0
            acc50 = int(b50['correct']) * 100.0 / 5000.0
            gain_updates = round(acc_fix - acc10, 4)
            rem_data = round(acc50 - acc_fix, 4)
            total_gap = round(acc50 - acc10, 4)
            pct_updates = round(gain_updates * 100.0 / total_gap, 2) if total_gap != 0 else 0.0
            pct_data = round(rem_data * 100.0 / total_gap, 2) if total_gap != 0 else 0.0
            row = {
                'dataset': 'cifar10',
                'split': 'val',
                'architecture': arch,
                'seed_or_summary': f'seed_{seed}',
                'split_seed': int(b10['split_seed']),
                'train_seed': seed,
                'correct_10_3600': int(b10['correct']),
                'acc_10_3600_pct': round(acc10, 4),
                'correct_10_fixed17600': int(fx['correct']),
                'acc_10_fixed17600_pct': round(acc_fix, 4),
                'correct_50_17600': int(b50['correct']),
                'acc_50_17600_pct': round(acc50, 4),
                'gain_from_updates_pp': gain_updates,
                'remaining_data_gap_pp': rem_data,
                'total_50_minus_10_pp': total_gap,
                'pct_gap_explained_by_updates': pct_updates,
                'pct_gap_remaining_for_data': pct_data,
                'best_eval_fixed17600': int(fx['best_epoch']),
                'best_step_fixed17600': int(fx['best_global_step']),
                'best_epoch_50_17600': int(b50['best_epoch']),
            }
            seed_rows.append(row)
            comparison_rows.append(row)

        def _ms(field: str) -> tuple[float, float]:
            vals = [float(r[field]) for r in seed_rows]
            return round(statistics.mean(vals), 4), round(statistics.stdev(vals), 4)

        m_10, sd_10 = _ms('acc_10_3600_pct')
        m_fx, sd_fx = _ms('acc_10_fixed17600_pct')
        m_50, sd_50 = _ms('acc_50_17600_pct')
        m_upd, sd_upd = _ms('gain_from_updates_pp')
        m_dat, sd_dat = _ms('remaining_data_gap_pp')
        m_tot, sd_tot = _ms('total_50_minus_10_pp')
        pct_upd_mean = round(m_upd * 100.0 / m_tot, 2) if m_tot != 0 else 0.0
        pct_dat_mean = round(m_dat * 100.0 / m_tot, 2) if m_tot != 0 else 0.0

        summary_row = {
            'dataset': 'cifar10',
            'split': 'val',
            'architecture': arch,
            'seed_or_summary': 'mean_sd',
            'split_seed': '',
            'train_seed': '',
            'correct_10_3600': '',
            'acc_10_3600_pct': f'{m_10:.4f} +/- {sd_10:.4f}',
            'correct_10_fixed17600': '',
            'acc_10_fixed17600_pct': f'{m_fx:.4f} +/- {sd_fx:.4f}',
            'correct_50_17600': '',
            'acc_50_17600_pct': f'{m_50:.4f} +/- {sd_50:.4f}',
            'gain_from_updates_pp': f'{m_upd:+.4f} +/- {sd_upd:.4f}',
            'remaining_data_gap_pp': f'{m_dat:+.4f} +/- {sd_dat:.4f}',
            'total_50_minus_10_pp': f'{m_tot:+.4f} +/- {sd_tot:.4f}',
            'pct_gap_explained_by_updates': pct_upd_mean,
            'pct_gap_remaining_for_data': pct_dat_mean,
            'best_eval_fixed17600': '',
            'best_step_fixed17600': '',
            'best_epoch_50_17600': '',
        }
        comparison_rows.append(summary_row)
        aggregates[arch] = {
            'acc_10_3600_mean_pct': m_10, 'acc_10_3600_sd_pct': sd_10,
            'acc_10_fixed17600_mean_pct': m_fx, 'acc_10_fixed17600_sd_pct': sd_fx,
            'acc_50_17600_mean_pct': m_50, 'acc_50_17600_sd_pct': sd_50,
            'gain_from_updates_mean_pp': m_upd, 'gain_from_updates_sd_pp': sd_upd,
            'remaining_data_gap_mean_pp': m_dat, 'remaining_data_gap_sd_pp': sd_dat,
            'total_50_minus_10_mean_pp': m_tot, 'total_50_minus_10_sd_pp': sd_tot,
            'pct_gap_explained_by_updates_mean': pct_upd_mean,
            'pct_gap_remaining_for_data_mean': pct_dat_mean,
        }
    return comparison_rows, aggregates


def plot_rq4_learning_curves(curve_rows: list[dict], out_dir: Path) -> tuple[Path, Path]:
    """Plot 3-seed mean +/- SD validation learning curves vs optimizer steps (176..17,600)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=False, constrained_layout=True)
    titles = {'resnet': 'ResNet-20 (CIFAR-10 val)', 'vit': 'ViT gốc (CIFAR-10 val)'}

    for ax, arch in zip(axes, ('resnet', 'vit'), strict=True):
        by_regime: dict[str, dict[int, list[float]]] = {
            '10_fixed17600': {},
            '50_baseline': {},
        }
        ref_10_3600: list[float] = []
        for row in curve_rows:
            if row['architecture'] != arch:
                continue
            step = int(row['global_step'])
            regime = row['regime']
            acc = float(row['val_accuracy']) * 100.0
            if regime in by_regime:
                by_regime[regime].setdefault(step, []).append(acc)
            elif regime == '10_baseline_final':
                ref_10_3600.append(acc)

        styles = {
            '10_fixed17600': ('#1b6ca8', '-', '10% Fixed Updates (17.6k bước)'),
            '50_baseline': ('#c0392b', '--', '50% Baseline (17.6k bước)'),
        }
        for regime, (color, ls, label) in styles.items():
            steps = sorted(by_regime[regime])
            means = [statistics.mean(by_regime[regime][s]) for s in steps]
            sds = [statistics.stdev(by_regime[regime][s]) if len(by_regime[regime][s]) > 1 else 0.0 for s in steps]
            lo = [m - sd for m, sd in zip(means, sds)]
            hi = [m + sd for m, sd in zip(means, sds)]
            ax.plot(steps, means, color=color, linestyle=ls, linewidth=2.0, label=label)
            ax.fill_between(steps, lo, hi, color=color, alpha=0.16)

        if ref_10_3600:
            ref_mean = statistics.mean(ref_10_3600)
            ax.axhline(ref_mean, color='#555555', linestyle=':', linewidth=1.4,
                       label=f'10% Baseline (3.6k bước, {ref_mean:.2f}%)')

        ax.set_title(titles[arch], fontsize=11, fontweight='bold')
        ax.set_xlabel('Bước cập nhật (optimizer steps)', fontsize=10)
        ax.set_ylabel('Validation accuracy (%)', fontsize=10)
        ax.set_xlim(0, 17800)
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.legend(loc='lower right', fontsize=8.5, frameon=True)

    fig.suptitle('RQ4 · Fixed Updates (17.600 bước, 3 seed 42/43/44, split=val)', fontsize=12, fontweight='bold')
    png_path = out_dir / 'rq4_learning_curves.png'
    pdf_path = out_dir / 'rq4_learning_curves.pdf'
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def collect_fixed_updates(
    device: str = 'cuda',
    root: Path = Path('.'),
    out_dir: Path | None = None,
) -> dict:
    """Audit all 6 Milestone C runs, verify LR parity vs 50% baselines, export predictions, CSVs, and plots."""
    target_dir = (root / FIXED_UPDATES_OUT_DIR) if out_dir is None else out_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    pred_delivery_dir = root / PREDICTIONS_DELIVERY_DIR
    pred_delivery_dir.mkdir(parents=True, exist_ok=True)

    reg_path = root / 'results/extension/registry/extension_registry.csv'
    baseline_rows = [
        r for r in load_runs(reg_path)
        if r.get('milestone') == 'baseline_v1' and r.get('dataset') == 'cifar10' and r.get('ratio') in ('0.10', '0.50')
    ]
    baseline_by_key = {
        (r['architecture'], f"{float(r['ratio']):.2f}", int(r['train_seed'])): r
        for r in baseline_rows
    }

    specs = build_fixed_updates_specs()
    collected_rows: list[dict] = []
    checksum_entries: dict[str, dict] = {}
    sha_lines: list[str] = []
    curve_rows: list[dict] = []

    for spec in specs:
        run_dir = root / spec.run_dir
        required = ('config.yaml', 'metadata.json', 'metrics.csv', 'best.pt', 'last.pt')
        missing = [name for name in required if not (run_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f'{run_dir}: missing required files {missing}')

        expected_cfg = yaml.safe_load((root / spec.config_path).read_text(encoding='utf-8'))
        actual_cfg = yaml.safe_load((run_dir / 'config.yaml').read_text(encoding='utf-8'))
        if actual_cfg != expected_cfg:
            raise ValueError(f'{run_dir}: config.yaml differs from locked {spec.config_path}')

        metadata = json.loads((run_dir / 'metadata.json').read_text(encoding='utf-8'))
        if metadata.get('config') != actual_cfg:
            raise ValueError(f'{run_dir}: metadata.json config differs')
        expected_params = EXPECTED_PARAMS[('cifar10', spec.architecture)]
        if int(metadata['parameters']) != expected_params:
            raise ValueError(f'{run_dir}: expected {expected_params} params, got {metadata["parameters"]}')

        manifest_rel = manifest_path_for('cifar10', spec.split_seed)
        manifest = load_manifest(spec.split_seed, splits_directory('cifar10'))
        expected_manifest_sha = manifest_digest(manifest)
        if metadata.get('manifest_sha256') != expected_manifest_sha:
            raise ValueError(f'{run_dir}: metadata manifest_sha256 differs')

        best_path = run_dir / 'best.pt'
        last_path = run_dir / 'last.pt'
        best_state = load_checkpoint(best_path)
        last_state = load_checkpoint(last_path)
        if best_state.get('config') != actual_cfg or last_state.get('config') != actual_cfg:
            raise ValueError(f'{run_dir}: checkpoint config differs')
        if (best_state.get('manifest_sha256') != expected_manifest_sha
                or last_state.get('manifest_sha256') != expected_manifest_sha):
            raise ValueError(f'{run_dir}: checkpoint manifest_sha256 differs')

        history = load_runs(run_dir / 'metrics.csv')
        if len(history) != EXPECTED_NUM_EVALS or len(last_state.get('history', [])) != EXPECTED_NUM_EVALS:
            raise ValueError(f'{run_dir}: expected {EXPECTED_NUM_EVALS} eval rows in history')

        expected_steps = [FIXED_EVAL_EVERY_STEPS * i for i in range(1, EXPECTED_NUM_EVALS + 1)]
        if [int(h['global_step']) for h in history] != expected_steps:
            raise ValueError(f'{run_dir}: global_step history does not match 176..17600')

        for saved, logged in zip(last_state['history'], history, strict=True):
            if any(
                not math.isclose(float(logged[k]), float(v), rel_tol=0, abs_tol=1e-12)
                for k, v in saved.items()
            ):
                raise ValueError(f'{run_dir}: metrics.csv differs from last.pt at eval {logged["eval_index"]}')

        last_row = history[-1]
        if int(last_row['passes_completed']) != EXPECTED_PASSES_COMPLETED_17600:
            raise ValueError(f'{run_dir}: expected passes_completed={EXPECTED_PASSES_COMPLETED_17600}, got {last_row["passes_completed"]}')
        if int(last_row['samples_seen']) != EXPECTED_SAMPLES_SEEN_17600:
            raise ValueError(f'{run_dir}: expected samples_seen={EXPECTED_SAMPLES_SEEN_17600}, got {last_row["samples_seen"]}')

        # Verify exact LR sequence parity against the corresponding 50% CIFAR-10 baseline
        b50 = baseline_by_key[(spec.architecture, '0.50', spec.train_seed)]
        b50_history = load_runs(root / b50['metrics_path'])
        if len(b50_history) != EXPECTED_NUM_EVALS:
            raise ValueError(f'Baseline 50% metrics unexpected length for {spec.architecture} seed {spec.train_seed}')
        max_lr_diff = 0.0
        for h_fx, h_50 in zip(history, b50_history, strict=True):
            if int(h_fx['global_step']) != int(h_50['global_step']):
                raise ValueError(f'{run_dir}: global_step differs from 50% baseline')
            diff = abs(float(h_fx['lr']) - float(h_50['lr']))
            if diff > max_lr_diff:
                max_lr_diff = diff
            if diff > 1e-12:
                raise ValueError(f'{run_dir}: LR mismatch vs 50% baseline at step {h_fx["global_step"]}: diff={diff}')
            curve_rows.append({
                'architecture': spec.architecture,
                'train_seed': spec.train_seed,
                'split_seed': spec.split_seed,
                'regime': '10_fixed17600',
                'global_step': int(h_fx['global_step']),
                'val_accuracy': float(h_fx['val_accuracy']),
                'val_loss': float(h_fx['val_loss']),
                'lr': float(h_fx['lr']),
                'samples_seen': int(h_fx['samples_seen']),
            })
            curve_rows.append({
                'architecture': spec.architecture,
                'train_seed': spec.train_seed,
                'split_seed': spec.split_seed,
                'regime': '50_baseline',
                'global_step': int(h_50['global_step']),
                'val_accuracy': float(h_50['val_accuracy']),
                'val_loss': float(h_50['val_loss']),
                'lr': float(h_50['lr']),
                'samples_seen': int(h_50['epoch']) * 22500,
            })

        b10 = baseline_by_key[(spec.architecture, '0.10', spec.train_seed)]
        curve_rows.append({
            'architecture': spec.architecture,
            'train_seed': spec.train_seed,
            'split_seed': spec.split_seed,
            'regime': '10_baseline_final',
            'global_step': 3600,
            'val_accuracy': float(b10['accuracy']),
            'val_loss': '',
            'lr': '',
            'samples_seen': 450000,
        })

        events_dir = run_dir / 'tensorboard'
        if not events_dir.is_dir():
            raise FileNotFoundError(f'{run_dir}: missing tensorboard directory')
        events = EventAccumulator(str(events_dir), size_guidance={'scalars': 0}).Reload()
        if 'val_accuracy' not in events.Tags().get('scalars', []):
            raise ValueError(f'{run_dir}: missing val_accuracy scalar in TensorBoard')
        if [item.step for item in events.Scalars('val_accuracy')] != expected_steps:
            raise ValueError(f'{run_dir}: TensorBoard steps do not match 176..17600')

        eval_result = evaluate_checkpoint(best_path, actual_cfg, split='val', device=device)
        if (eval_result['total'] != 5000
                or eval_result['correct'] != round(float(last_state['best_val_accuracy']) * 5000)):
            raise ValueError(f'{run_dir}: validation count mismatch with best_val_accuracy')
        if int(best_state['epoch']) != int(last_state['best_epoch']):
            raise ValueError(f'{run_dir}: best.pt eval_index mismatch with last.pt')

        best_sha = sha256_file(best_path)
        last_sha = sha256_file(last_path)
        config_sha = sha256_file(run_dir / 'config.yaml')
        metadata_sha = sha256_file(run_dir / 'metadata.json')
        metrics_sha = sha256_file(run_dir / 'metrics.csv')

        eval_payload = dict(eval_result, checkpoint_sha256=best_sha, eval_device=device)
        predictions_path = run_dir / 'predictions_val.json'
        predictions_path.write_text(json.dumps(eval_payload), encoding='utf-8')
        predictions_sha = sha256_file(predictions_path)

        delivery_path = pred_delivery_dir / f'{spec.run_id}.json'
        shutil.copy2(predictions_path, delivery_path)
        if sha256_file(delivery_path) != predictions_sha:
            raise RuntimeError(f'{delivery_path}: copy checksum mismatch')

        total_seconds = sum(float(h['train_seconds']) for h in history)
        row = {
            'run_id': spec.run_id,
            'milestone': 'C',
            'dataset': 'cifar10',
            'architecture': spec.architecture,
            'model': actual_cfg['model']['factory'],
            'ratio': '0.10',
            'split': 'val',
            'split_seed': spec.split_seed,
            'train_seed': spec.train_seed,
            'params': expected_params,
            'manifest_path': manifest_rel.as_posix(),
            'manifest_sha256': expected_manifest_sha,
            'config_path': (spec.run_dir / 'config.yaml').as_posix(),
            'checkpoint_path': (spec.run_dir / 'best.pt').as_posix(),
            'checkpoint_sha256': best_sha,
            'last_checkpoint_sha256': last_sha,
            'metrics_path': (spec.run_dir / 'metrics.csv').as_posix(),
            'metrics_sha256': metrics_sha,
            'predictions_path': delivery_path.as_posix(),
            'predictions_sha256': predictions_sha,
            'commit': metadata.get('commit', ''),
            'source_sha256': metadata.get('source_sha256', ''),
            'best_epoch': int(best_state['epoch']),
            'best_global_step': int(best_state['global_step']),
            'correct': int(eval_result['correct']),
            'total': 5000,
            'accuracy': eval_result['accuracy'],
            'global_step': int(last_state['global_step']),
            'max_steps': FIXED_MAX_STEPS,
            'eval_every_steps': FIXED_EVAL_EVERY_STEPS,
            'passes_completed': int(last_row['passes_completed']),
            'samples_seen': int(last_row['samples_seen']),
            'lr_parity_max_abs_diff': max_lr_diff,
            'train_seconds_total': total_seconds,
            'device': metadata.get('device', device),
            'python': metadata.get('python', ''),
            'torch': metadata.get('torch', ''),
            'status': 'verified_val_post_test',
            'evaluated_utc': datetime.now(timezone.utc).isoformat(),
        }
        collected_rows.append(row)

        entry = {
            'checkpoint_path': row['checkpoint_path'],
            'checkpoint_sha256': best_sha,
            'last_checkpoint_path': (spec.run_dir / 'last.pt').as_posix(),
            'last_checkpoint_sha256': last_sha,
            'config_path': row['config_path'],
            'config_sha256': config_sha,
            'metadata_path': (spec.run_dir / 'metadata.json').as_posix(),
            'metadata_sha256': metadata_sha,
            'metrics_path': row['metrics_path'],
            'metrics_sha256': metrics_sha,
            'predictions_path': row['predictions_path'],
            'predictions_sha256': predictions_sha,
            'manifest_path': row['manifest_path'],
            'manifest_sha256': expected_manifest_sha,
        }
        checksum_entries[spec.run_id] = entry
        for p_key, h_key in (
            ('checkpoint_path', 'checkpoint_sha256'),
            ('last_checkpoint_path', 'last_checkpoint_sha256'),
            ('config_path', 'config_sha256'),
            ('metadata_path', 'metadata_sha256'),
            ('metrics_path', 'metrics_sha256'),
            ('predictions_path', 'predictions_sha256'),
        ):
            sha_lines.append(f'{entry[h_key]}  {entry[p_key]}')

        print(
            f"[COLLECT] {spec.run_id}: {eval_result['correct']}/5000 ({eval_result['accuracy']:.4%}) "
            f"@ eval {best_state['epoch']} (step {best_state['global_step']}) | max_lr_diff={max_lr_diff:.2e}",
            flush=True,
        )

    write_csv(target_dir / 'fixed_updates_runs.csv', collected_rows, FIXED_UPDATES_RUN_FIELDS)
    (target_dir / 'fixed_updates_checksums.json').write_text(
        json.dumps(checksum_entries, indent=2) + '\n', encoding='utf-8',
    )
    (target_dir / 'fixed_updates_checksums.sha256.txt').write_text(
        '\n'.join(sha_lines) + '\n', encoding='utf-8',
    )

    comparison_rows, aggregates = compute_rq4_comparison(collected_rows, baseline_rows)
    write_csv(target_dir / 'rq4_comparison.csv', comparison_rows, list(comparison_rows[0]))
    write_csv(target_dir / 'rq4_learning_curves.csv', curve_rows, list(curve_rows[0]))
    plot_rq4_learning_curves(curve_rows, target_dir)

    summary = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'milestone': 'C',
        'question': 'RQ4',
        'scope': 'CIFAR-10 validation only (ResNet and ViT, 3 seeds 42/43/44); excludes ViT-Conv and CIFAR-100',
        'executed_after_test_observation': True,
        'post_test_reference_commit': 'e60fe9a',
        'max_steps': FIXED_MAX_STEPS,
        'eval_every_steps': FIXED_EVAL_EVERY_STEPS,
        'scheduler_t_max': EXPECTED_NUM_EVALS,
        'passes_completed_17600': EXPECTED_PASSES_COMPLETED_17600,
        'samples_seen_17600': EXPECTED_SAMPLES_SEEN_17600,
        'baseline_50_samples_17600': BASELINE_50_SAMPLES_17600,
        'aggregates': aggregates,
    }
    (target_dir / 'rq4_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('init-configs', 'train', 'collect'), required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--max-workers', type=int, default=6)
    args = parser.parse_args()

    if args.stage == 'init-configs':
        written = init_configs()
        print(f'Generated {len(written)} locked configs in {FIXED_UPDATES_CONFIG_DIR.as_posix()}/')
    elif args.stage == 'train':
        train_fixed_updates(device=args.device, max_workers=args.max_workers)
    elif args.stage == 'collect':
        summary = collect_fixed_updates(device=args.device)
        print(json.dumps(summary['aggregates'], indent=2))


if __name__ == '__main__':
    main()
