# Người phụ trách: Minh (cấu hình mở rộng, quy ước run ID, registry, kiểm tra checksum và profiling).
"""Manage locked CIFAR-100 / ViT-Conv 100-epoch extension configs, runs, registry, and profiling."""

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

import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from scripts.reproduce_week4 import check_history, load_runs, write_csv
from src.checkpoint import load_checkpoint
from src.data import load_manifest, manifest_digest, splits_directory
from src.evaluate import evaluate_checkpoint

CONFIG_TEMPLATES = {
    ('cifar10', 'vit_conv'): Path('configs/extension/vit_conv_cifar10.yaml'),
    ('cifar100', 'resnet'): Path('configs/extension/resnet_cifar100.yaml'),
    ('cifar100', 'vit'): Path('configs/extension/vit_cifar100.yaml'),
    ('cifar100', 'vit_conv'): Path('configs/extension/vit_conv_cifar100.yaml'),
}

OWNER_HEADERS = {
    'resnet': 'Minh',
    'vit': 'Lan Anh',
    'vit_conv': 'Lan Anh',
}

EXPECTED_PARAMS = {
    ('cifar10', 'resnet'): 272474,
    ('cifar10', 'vit'): 274282,
    ('cifar10', 'vit_conv'): 280218,
    ('cifar100', 'resnet'): 278324,
    ('cifar100', 'vit'): 283012,
    ('cifar100', 'vit_conv'): 288948,
}

# Thứ tự chạy ưu tiên theo Ke_hoach_phan_cong_nhom_20.md (Buổi 4 -> 5-6 -> 7-8).
SEED_MILESTONE_ORDER = (
    ('A', 'cifar10', 'vit_conv', 10),
    ('A', 'cifar100', 'resnet', 10),
    ('A', 'cifar100', 'vit', 10),
    ('A', 'cifar100', 'vit_conv', 10),
    ('A', 'cifar10', 'vit_conv', 100),
    ('A', 'cifar100', 'resnet', 100),
    ('A', 'cifar100', 'vit', 100),
    ('A', 'cifar100', 'vit_conv', 100),
    ('A', 'cifar10', 'vit_conv', 50),
    ('B', 'cifar100', 'resnet', 50),
    ('B', 'cifar100', 'vit', 50),
    ('B', 'cifar100', 'vit_conv', 50),
)

EXTENSION_RUNS_CONFIG_DIR = Path('configs/extension/runs')
EXTENSION_RUNS_DIR = Path('runs/extension')
REGISTRY_DIR = Path('results/extension/registry')

EXTENSION_REGISTRY_FIELDS = [
    'run_id', 'milestone', 'dataset', 'architecture', 'model', 'ratio',
    'split', 'split_seed', 'train_seed', 'params', 'manifest_path',
    'manifest_sha256', 'config_path', 'checkpoint_path', 'checkpoint_sha256',
    'last_checkpoint_sha256', 'metrics_path', 'metrics_sha256',
    'predictions_path', 'predictions_sha256', 'commit', 'source_sha256',
    'best_epoch', 'correct', 'total', 'accuracy', 'global_step',
    'train_seconds_total', 'device', 'gpu', 'python', 'torch',
    'status', 'evaluated_utc',
]

RQ1_FIELDS = [
    'dataset', 'split', 'ratio', 'split_seed', 'train_seed',
    'architecture', 'manifest_sha256', 'correct', 'total',
]


@dataclass(frozen=True)
class ExtensionRunSpec:
    run_id: str
    milestone: str
    dataset: str
    architecture: str
    pct: int
    ratio: str
    train_seed: int
    split_seed: int
    config_path: Path
    run_dir: Path


def build_run_specs(
    seeds: tuple[int, ...] = (42, 43, 44),
    milestone: str = 'AB',
    *,
    config_dir: Path = EXTENSION_RUNS_CONFIG_DIR,
    runs_dir: Path = EXTENSION_RUNS_DIR,
) -> list[ExtensionRunSpec]:
    """Build deterministic run specs matching the canonical run_id and milestone rules."""
    allowed_milestones = {'A': {'A'}, 'B': {'B'}, 'AB': {'A', 'B'}}[milestone]
    specs = []
    for seed in seeds:
        if seed not in (42, 43, 44):
            raise ValueError(f'Unsupported train seed: {seed}')
        split_seed = seed + 1984
        for item_milestone, dataset, architecture, pct in SEED_MILESTONE_ORDER:
            if item_milestone not in allowed_milestones:
                continue
            run_id = f'{dataset}_{architecture}_{pct}_seed{seed}'
            specs.append(ExtensionRunSpec(
                run_id=run_id,
                milestone=item_milestone,
                dataset=dataset,
                architecture=architecture,
                pct=pct,
                ratio=f'{pct / 100:.2f}',
                train_seed=seed,
                split_seed=split_seed,
                config_path=config_dir / f'{run_id}.yaml',
                run_dir=runs_dir / run_id,
            ))
    return specs


def build_config_dict(spec: ExtensionRunSpec, root: Path = Path('.')) -> dict:
    """Create a locked 100-epoch config dict from the canonical dataset/architecture template."""
    template_path = root / CONFIG_TEMPLATES[(spec.dataset, spec.architecture)]
    config = yaml.safe_load(template_path.read_text(encoding='utf-8'))
    config['seed'] = spec.train_seed
    config['data']['dataset'] = spec.dataset
    config['data']['split_seed'] = spec.split_seed
    config['data']['ratio'] = str(spec.ratio)
    config['data']['splits_dir'] = splits_directory(spec.dataset)
    config['training']['epochs'] = 100
    return config


def init_configs(root: Path = Path('.')) -> list[Path]:
    """Generate all 36 locked Milestone A+B YAML files under configs/extension/runs/."""
    out_dir = root / EXTENSION_RUNS_CONFIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for spec in build_run_specs(seeds=(42, 43, 44), milestone='AB', config_dir=EXTENSION_RUNS_CONFIG_DIR):
        cfg = build_config_dict(spec, root=root)
        owner = OWNER_HEADERS[spec.architecture]
        header = (
            f"# Người phụ trách: {owner} (cấu hình {spec.architecture} trên {spec.dataset.upper()}, "
            f"{spec.pct}% dữ liệu, seed {spec.train_seed}/split {spec.split_seed}, Mốc {spec.milestone}).\n"
            f"# Mã định danh lượt chạy (run_id): {spec.run_id}\n"
        )
        body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        target = root / spec.config_path
        target.write_text(header + body, encoding='utf-8')
        written.append(target)
    return written


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_path_for(dataset: str, split_seed: int) -> Path:
    return Path(splits_directory(dataset)) / f'split_seed{split_seed}_manifest.json'


def inspect_completed_run(spec: ExtensionRunSpec, root: Path = Path('.')) -> tuple[dict, dict] | None:
    """Return (last_state, config) if run_dir finished all 100 epochs, or None if not yet complete."""
    run_dir = root / spec.run_dir
    last_path = run_dir / 'last.pt'
    if not last_path.is_file():
        return None
    expected_cfg = yaml.safe_load((root / spec.config_path).read_text(encoding='utf-8'))
    last = load_checkpoint(last_path)
    if last.get('config') != expected_cfg:
        raise ValueError(f'{run_dir}: checkpoint config differs from {spec.config_path}')
    manifest = load_manifest(spec.split_seed, splits_directory(spec.dataset))
    if last.get('manifest_sha256') != manifest_digest(manifest):
        raise ValueError(f'{run_dir}: checkpoint manifest differs from {spec.dataset} split {spec.split_seed}')
    if int(last['epoch']) == int(expected_cfg['training']['epochs']):
        return last, expected_cfg
    return None


def train_seed(seed: int, milestone: str = 'AB', device: str = 'cuda', root: Path = Path('.')) -> None:
    """Run or resume each locked Milestone A/B config sequentially via src.train."""
    specs = build_run_specs(seeds=(seed,), milestone=milestone)
    for idx, spec in enumerate(specs, start=1):
        if not (root / spec.config_path).is_file():
            raise FileNotFoundError(f'Missing locked config: {spec.config_path}. Run --stage init-configs first.')
        run_dir = root / spec.run_dir
        done = inspect_completed_run(spec, root=root)
        if done is not None:
            last, _ = done
            print(
                f"[{idx}/{len(specs)}] [COMPLETE] {spec.run_id} "
                f"(epoch {last['epoch']}, best={last['best_val_accuracy']:.4f} @ epoch {last['best_epoch']})",
                flush=True,
            )
            continue
        cmd = [
            sys.executable, '-X', 'utf8', '-m', 'src.train',
            '--config', spec.config_path.as_posix(),
            '--run-dir', spec.run_dir.as_posix(),
            '--device', device,
        ]
        last_path = run_dir / 'last.pt'
        if last_path.is_file():
            cmd.extend(['--resume', last_path.as_posix()])
            action = 'RESUMING'
        else:
            action = 'STARTING'
        print(f'[{idx}/{len(specs)}] [{action}] {spec.run_id} ({spec.milestone})', flush=True)
        subprocess.run(cmd, cwd=root, check=True)


def collect_seed(
    seed: int,
    milestone: str = 'AB',
    device: str = 'cuda',
    root: Path = Path('.'),
    out_dir: Path | None = None,
) -> tuple[list[dict], dict]:
    """Audit, evaluate on validation split ONLY, and export CSV + SHA-256 checksums for one seed."""
    registry_dir = (root / REGISTRY_DIR) if out_dir is None else out_dir
    registry_dir.mkdir(parents=True, exist_ok=True)
    specs = build_run_specs(seeds=(seed,), milestone=milestone)
    rows: list[dict] = []
    checksum_entries: dict[str, dict] = {}
    sha_lines: list[str] = []

    for spec in specs:
        run_dir = root / spec.run_dir
        required_files = ('config.yaml', 'metadata.json', 'metrics.csv', 'best.pt', 'last.pt')
        missing = [name for name in required_files if not (run_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f'{run_dir}: missing required files {missing}')

        recipe_path = root / spec.config_path
        expected_cfg = yaml.safe_load(recipe_path.read_text(encoding='utf-8'))
        actual_cfg = yaml.safe_load((run_dir / 'config.yaml').read_text(encoding='utf-8'))
        if actual_cfg != expected_cfg:
            raise ValueError(f'{run_dir}: config.yaml differs from locked {spec.config_path}')
        if not isinstance(actual_cfg['data']['ratio'], str) or actual_cfg['data']['ratio'] != spec.ratio:
            raise ValueError(f'{run_dir}: ratio must be string {spec.ratio!r}')

        metadata = json.loads((run_dir / 'metadata.json').read_text(encoding='utf-8'))
        if metadata.get('config') != actual_cfg:
            raise ValueError(f'{run_dir}: metadata.json config differs')
        expected_params = EXPECTED_PARAMS[(spec.dataset, spec.architecture)]
        if int(metadata['parameters']) != expected_params:
            raise ValueError(f'{run_dir}: expected {expected_params} params, got {metadata["parameters"]}')

        manifest_rel = manifest_path_for(spec.dataset, spec.split_seed)
        manifest = load_manifest(spec.split_seed, splits_directory(spec.dataset))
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
        if len(history) != 100 or len(last_state.get('history', [])) != 100:
            raise ValueError(f'{run_dir}: expected 100 completed epochs')
        for saved, logged in zip(last_state['history'], history, strict=True):
            if (int(logged['epoch']) != int(saved['epoch'])
                    or int(logged['global_step']) != int(saved['global_step'])
                    or any(not math.isclose(float(logged[k]), float(v), rel_tol=0, abs_tol=1e-12)
                           for k, v in saved.items() if k not in ('epoch', 'global_step'))):
                raise ValueError(f'{run_dir}: metrics.csv differs from last.pt at epoch {logged["epoch"]}')

        events_dir = run_dir / 'tensorboard'
        if not events_dir.is_dir():
            raise FileNotFoundError(f'{run_dir}: missing tensorboard directory')
        events = EventAccumulator(str(events_dir), size_guidance={'scalars': 0}).Reload()
        if 'val_accuracy' not in events.Tags().get('scalars', []):
            raise ValueError(f'{run_dir}: missing val_accuracy scalar in TensorBoard')
        if [item.step for item in events.Scalars('val_accuracy')] != list(range(1, 101)):
            raise ValueError(f'{run_dir}: TensorBoard steps do not match 1..100')

        eval_result = evaluate_checkpoint(best_path, actual_cfg, split='val', device=device)
        if (eval_result['total'] != 5000
                or eval_result['correct'] != round(float(last_state['best_val_accuracy']) * 5000)):
            raise ValueError(f'{run_dir}: validation count mismatch with best_val_accuracy')
        if best_state['epoch'] != last_state['best_epoch']:
            raise ValueError(f'{run_dir}: best.pt epoch mismatch with last.pt')

        best_sha = sha256_file(best_path)
        last_sha = sha256_file(last_path)
        config_sha = sha256_file(run_dir / 'config.yaml')
        metadata_sha = sha256_file(run_dir / 'metadata.json')
        metrics_sha = sha256_file(run_dir / 'metrics.csv')

        eval_payload = dict(eval_result, checkpoint_sha256=best_sha, eval_device=device)
        predictions_path = run_dir / 'predictions_val.json'
        predictions_path.write_text(json.dumps(eval_payload), encoding='utf-8')
        predictions_sha = sha256_file(predictions_path)

        total_seconds = sum(float(h['train_seconds']) for h in history)
        synthetic_row = {
            'ratio': spec.ratio,
            'best_epoch': int(best_state['epoch']),
            'accuracy': eval_result['accuracy'],
            'total': 5000,
            'correct': eval_result['correct'],
            'split': 'val',
            'global_step': int(last_state['global_step']),
            'train_seconds_total': total_seconds,
        }
        history_errors = check_history(history, synthetic_row, epochs=100)
        if history_errors:
            raise ValueError(f'{run_dir}: history audit errors: {history_errors}')

        row = {
            'run_id': spec.run_id,
            'milestone': spec.milestone,
            'dataset': spec.dataset,
            'architecture': spec.architecture,
            'model': actual_cfg['model']['factory'],
            'ratio': spec.ratio,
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
            'predictions_path': (spec.run_dir / 'predictions_val.json').as_posix(),
            'predictions_sha256': predictions_sha,
            'commit': metadata.get('commit', ''),
            'source_sha256': metadata.get('source_sha256', ''),
            'best_epoch': int(best_state['epoch']),
            'correct': int(eval_result['correct']),
            'total': 5000,
            'accuracy': eval_result['accuracy'],
            'global_step': int(last_state['global_step']),
            'train_seconds_total': total_seconds,
            'device': metadata.get('device', device),
            'gpu': metadata.get('gpu', '') or '',
            'python': metadata.get('python', ''),
            'torch': metadata.get('torch', ''),
            'status': 'verified_val',
            'evaluated_utc': datetime.now(timezone.utc).isoformat(),
        }
        rows.append(row)

        run_checksums = {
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
        checksum_entries[spec.run_id] = run_checksums
        for p_key, h_key in (
            ('checkpoint_path', 'checkpoint_sha256'),
            ('last_checkpoint_path', 'last_checkpoint_sha256'),
            ('config_path', 'config_sha256'),
            ('metadata_path', 'metadata_sha256'),
            ('metrics_path', 'metrics_sha256'),
            ('predictions_path', 'predictions_sha256'),
        ):
            sha_lines.append(f'{run_checksums[h_key]}  {run_checksums[p_key]}')

        print(
            f"[COLLECT] {spec.run_id}: {eval_result['correct']}/5000 ({eval_result['accuracy']:.4%}) "
            f"@ epoch {best_state['epoch']} | sha256={best_sha[:12]}...",
            flush=True,
        )

    csv_path = registry_dir / f'seed{seed}_runs.csv'
    write_csv(csv_path, rows, EXTENSION_REGISTRY_FIELDS)
    checksums_json_path = registry_dir / f'seed{seed}_checksums.json'
    checksums_json_path.write_text(
        json.dumps(checksum_entries, indent=2) + '\n', encoding='utf-8',
    )
    checksums_txt_path = registry_dir / f'seed{seed}_checksums.sha256.txt'
    checksums_txt_path.write_text('\n'.join(sha_lines) + '\n', encoding='utf-8')
    return rows, checksum_entries


def merge_registries(root: Path = Path('.'), registry_dir: Path = REGISTRY_DIR) -> tuple[Path, Path]:
    """Merge the 18 locked CIFAR-10 baselines plus collected seed registries into unified CSVs."""
    out_dir = root / registry_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_rows: list[dict] = []
    seen_ids: set[str] = set()

    baseline_path = root / 'results/hien_week4/per_seed.csv'
    if baseline_path.is_file():
        for r in load_runs(baseline_path):
            if r.get('scope') != 'main':
                continue
            run_id = r['run_id']
            seen_ids.add(run_id)
            ckpt_rel = Path(r['checkpoint_path'].replace('\\', '/'))
            ckpt_abs = root / ckpt_rel
            last_sha = sha256_file(ckpt_abs.with_name('last.pt')) if ckpt_abs.with_name('last.pt').is_file() else ''
            meta = (json.loads(ckpt_abs.with_name('metadata.json').read_text(encoding='utf-8'))
                    if ckpt_abs.with_name('metadata.json').is_file() else {})
            merged_rows.append({
                'run_id': run_id,
                'milestone': 'baseline_v1',
                'dataset': 'cifar10',
                'architecture': r['architecture'],
                'model': r['model'],
                'ratio': f"{float(r['ratio']):.2f}",
                'split': r['split'],
                'split_seed': int(r['split_seed']),
                'train_seed': int(r['train_seed']),
                'params': int(r['params']),
                'manifest_path': manifest_path_for('cifar10', int(r['split_seed'])).as_posix(),
                'manifest_sha256': r['manifest_sha256'],
                'config_path': Path(r['config_path'].replace('\\', '/')).as_posix(),
                'checkpoint_path': ckpt_rel.as_posix(),
                'checkpoint_sha256': r['checkpoint_sha256'],
                'last_checkpoint_sha256': last_sha,
                'metrics_path': Path(r['metrics_path'].replace('\\', '/')).as_posix(),
                'metrics_sha256': r['metrics_sha256'],
                'predictions_path': '',
                'predictions_sha256': '',
                'commit': r['commit'],
                'source_sha256': r['source_sha256'],
                'best_epoch': int(r['best_epoch']),
                'correct': int(r['correct']),
                'total': int(r['total']),
                'accuracy': float(r['accuracy']),
                'global_step': int(r['global_step']),
                'train_seconds_total': float(r['train_seconds_total']),
                'device': meta.get('device', 'cuda'),
                'gpu': meta.get('gpu', '') or '',
                'python': meta.get('python', ''),
                'torch': meta.get('torch', ''),
                'status': r['audit_status'],
                'evaluated_utc': r['evaluated_utc'],
            })

    for seed in (42, 43, 44):
        seed_csv = out_dir / f'seed{seed}_runs.csv'
        if seed_csv.is_file():
            for r in load_runs(seed_csv):
                if r['run_id'] in seen_ids:
                    raise ValueError(f"Duplicate run_id in merge: {r['run_id']}")
                seen_ids.add(r['run_id'])
                merged_rows.append(r)

    reg_path = out_dir / 'extension_registry.csv'
    write_csv(reg_path, merged_rows, EXTENSION_REGISTRY_FIELDS)

    rq1_rows = [
        {
            'dataset': r['dataset'],
            'split': r['split'],
            'ratio': f"{float(r['ratio']):.2f}",
            'split_seed': int(r['split_seed']),
            'train_seed': int(r['train_seed']),
            'architecture': r['architecture'],
            'manifest_sha256': r['manifest_sha256'],
            'correct': int(r['correct']),
            'total': int(r['total']),
        }
        for r in merged_rows
        if r['split'] == 'val' and r['architecture'] in ('vit', 'vit_conv', 'resnet')
    ]
    rq1_rows.sort(key=lambda r: (r['dataset'], float(r['ratio']), r['split_seed'], r['train_seed'], r['architecture']))
    rq1_path = out_dir / 'rq1_val_input.csv'
    write_csv(rq1_path, rq1_rows, RQ1_FIELDS)
    return reg_path, rq1_path


def _legacy_epoch_averages() -> dict[tuple[str, str], dict]:
    """Summarize average seconds/epoch from the locked Week 4 CIFAR-10 runs for cross-check."""
    per_seed = Path('results/hien_week4/per_seed.csv')
    if not per_seed.is_file():
        return {}
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in load_runs(per_seed):
        if row.get('scope') != 'main':
            continue
        grouped.setdefault((row['architecture'], f"{float(row['ratio']):.2f}"), []).append(
            float(row['train_seconds_total']) / 100.0,
        )
    return {
        f'{arch}_{ratio}': {
            'mean_train_sec_per_epoch': round(statistics.mean(vals), 3),
            'projected_100ep_train_min': round(statistics.mean(vals) * 100.0 / 60.0, 2),
        }
        for (arch, ratio), vals in sorted(grouped.items())
    }


def run_profiling(device: str = 'cuda', root: Path = Path('.')) -> dict:
    """Measure 1-epoch training + validation runtime & peak CUDA memory without touching runs/extension."""
    targets = [
        ('cifar10', 'vit_conv', 10),
        ('cifar10', 'vit_conv', 100),
        ('cifar100', 'resnet', 10),
        ('cifar100', 'resnet', 100),
        ('cifar100', 'vit', 10),
        ('cifar100', 'vit', 100),
        ('cifar100', 'vit_conv', 10),
        ('cifar100', 'vit_conv', 100),
    ]
    profile_root = root / 'tmp/profile_extension'
    shutil.rmtree(profile_root, ignore_errors=True)
    profile_root.mkdir(parents=True, exist_ok=True)
    measurements: list[dict] = []

    try:
        for dataset, arch, pct in targets:
            spec = ExtensionRunSpec(
                run_id=f'prof_{dataset}_{arch}_{pct}_seed43',
                milestone='profile',
                dataset=dataset,
                architecture=arch,
                pct=pct,
                ratio=f'{pct / 100:.2f}',
                train_seed=43,
                split_seed=2027,
                config_path=Path(f'tmp/profile_extension/{dataset}_{arch}_{pct}.yaml'),
                run_dir=Path(f'tmp/profile_extension/run_{dataset}_{arch}_{pct}'),
            )
            cfg = build_config_dict(spec, root=root)
            cfg['training']['epochs'] = 1
            cfg_abs = root / spec.config_path
            cfg_abs.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
            started = time.perf_counter()
            subprocess.run(
                [
                    sys.executable, '-X', 'utf8', '-m', 'src.train',
                    '--config', spec.config_path.as_posix(),
                    '--run-dir', spec.run_dir.as_posix(),
                    '--device', device,
                ],
                cwd=root,
                check=True,
            )
            wall_seconds = time.perf_counter() - started
            row = load_runs(root / spec.run_dir / 'metrics.csv')[0]
            epoch_seconds = float(row['epoch_seconds'])
            train_seconds = float(row['train_seconds'])
            peak_cuda_mb = float(row['peak_cuda_mb'])
            est_100_min = epoch_seconds * 100.0 / 60.0
            measurements.append({
                'dataset': dataset,
                'architecture': arch,
                'pct': pct,
                'ratio': spec.ratio,
                'epoch_1_wall_seconds': round(wall_seconds, 2),
                'train_seconds': round(train_seconds, 3),
                'epoch_seconds': round(epoch_seconds, 3),
                'peak_cuda_mb': round(peak_cuda_mb, 2),
                'projected_100ep_min': round(est_100_min, 2),
                'projected_with_15pct_buffer_min': round(est_100_min * 1.15, 2),
            })

        # Interpolate 50% estimate linearly by batch count ratio (176/352 = 0.50 of 100%).
        by_key = {(m['dataset'], m['architecture'], m['pct']): m for m in measurements}
        per_seed_estimates = {}
        for dataset, arch in (('cifar10', 'vit_conv'), ('cifar100', 'resnet'), ('cifar100', 'vit'), ('cifar100', 'vit_conv')):
            p10 = by_key[(dataset, arch, 10)]['projected_with_15pct_buffer_min']
            p100 = by_key[(dataset, arch, 100)]['projected_with_15pct_buffer_min']
            p50 = round(p100 * (176.0 / 352.0), 2)
            per_seed_estimates[f'{dataset}_{arch}'] = {'10%': p10, '50%': p50, '100%': p100}

        milestone_a_min = round(sum(
            per_seed_estimates[f'{ds}_{arch}'][f'{pct}%']
            for m, ds, arch, pct in SEED_MILESTONE_ORDER if m == 'A'
        ), 2)
        milestone_b_min = round(sum(
            per_seed_estimates[f'{ds}_{arch}'][f'{pct}%']
            for m, ds, arch, pct in SEED_MILESTONE_ORDER if m == 'B'
        ), 2)

        summary = {
            'measured_utc': datetime.now(timezone.utc).isoformat(),
            'device': device,
            'cuda_available': torch.cuda.is_available(),
            'python': sys.version.split()[0],
            'torch': str(torch.__version__),
            'measurements': measurements,
            'per_seed_projected_minutes_with_buffer': per_seed_estimates,
            'per_seed_milestone_A_minutes': milestone_a_min,
            'per_seed_milestone_B_minutes': milestone_b_min,
            'per_seed_milestone_AB_minutes': round(milestone_a_min + milestone_b_min, 2),
            'legacy_cifar10_week4_averages': _legacy_epoch_averages(),
        }
        out_path = root / REGISTRY_DIR / 'profiling_summary.json'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        return summary
    finally:
        shutil.rmtree(profile_root, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--stage',
        choices=('init-configs', 'train', 'collect', 'merge', 'profile'),
        required=True,
    )
    parser.add_argument('--seed', type=int, choices=(42, 43, 44), default=43)
    parser.add_argument('--milestone', choices=('A', 'B', 'AB'), default='AB')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()

    if args.stage == 'init-configs':
        written = init_configs()
        print(f'Generated {len(written)} locked configs in {EXTENSION_RUNS_CONFIG_DIR.as_posix()}/')
    elif args.stage == 'train':
        train_seed(args.seed, milestone=args.milestone, device=args.device)
    elif args.stage == 'collect':
        collect_seed(args.seed, milestone=args.milestone, device=args.device)
    elif args.stage == 'merge':
        reg_path, rq1_path = merge_registries()
        print(f'Wrote {reg_path.as_posix()} and {rq1_path.as_posix()}')
    elif args.stage == 'profile':
        summary = run_profiling(device=args.device)
        print(json.dumps({
            'per_seed_milestone_A_minutes': summary['per_seed_milestone_A_minutes'],
            'per_seed_milestone_B_minutes': summary['per_seed_milestone_B_minutes'],
            'per_seed_milestone_AB_minutes': summary['per_seed_milestone_AB_minutes'],
        }, indent=2))


if __name__ == '__main__':
    main()
