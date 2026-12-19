"""Kiểm tra khóa danh sách checkpoint và chạy đánh giá một lần trên tập test cho cả baseline lẫn mở rộng."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

import torch
import yaml

from scripts.audit_baselines import OUTPUT, expected_recipe_path, load_runs, mean_std, write_csv
from scripts.extension_registry import build_run_specs, sha256_file
from scripts.paired_analysis import checked_arrays, compare, paired_effects
from src.checkpoint import load_checkpoint
from src.data import manifest_digest
from src.evaluate import RUNS_CSV_FIELDNAMES, build_run_row, checked_config, evaluate_checkpoint


def preflight_baseline(selected: list[dict], root: Path = Path('.')) -> list[str]:
    """Đối chiếu 18 checkpoint baseline CIFAR-10 với cấu hình YAML khóa, manifest, lịch sử 100 epoch và SHA-256."""
    expected = {
        (arch, ratio, seed + 1984, seed)
        for arch in ('vit', 'resnet')
        for ratio in ('0.10', '0.50', '1.00')
        for seed in (42, 43, 44)
    }
    identities = [
        (r['architecture'], f"{float(r['ratio']):.2f}", int(r['split_seed']), int(r['train_seed']))
        for r in selected
    ]
    errors = []
    if len(identities) != len(expected) or set(identities) != expected:
        errors.append('Expected exactly the 18 locked architecture/ratio/seed combinations')

    for row, identity in zip(selected, identities, strict=True):
        if row['audit_status'] != 'saved_log_consistent' or identity not in expected:
            errors.append(f"{row['run_id']}: invalid validation evidence or identity")
            continue
        arch, ratio, _, seed = identity
        pct = round(float(ratio) * 100)
        recipe = root / expected_recipe_path('main', arch, pct, seed)
        checkpoint = root / Path(row['checkpoint_path'].replace('\\', '/'))
        config_path = root / Path(row['config_path'].replace('\\', '/'))
        last_path = checkpoint.with_name('last.pt')
        meta_path = checkpoint.with_name('metadata.json')
        if not all(p.is_file() for p in (checkpoint, config_path, last_path, meta_path, recipe)):
            errors.append(f"{row['run_id']}: checkpoint/config/metadata missing")
            continue
        if (checkpoint.name != 'best.pt'
                or config_path != checkpoint.with_name('config.yaml')
                or checkpoint.parent.name != row['run_id']
                or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != row['checkpoint_sha256']):
            errors.append(f"{row['run_id']}: checkpoint identity or SHA-256 differs")
            continue

        config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if config != yaml.safe_load(recipe.read_text(encoding='utf-8')) or meta.get('config') != config:
            errors.append(f"{row['run_id']}: config differs from locked recipe")
            continue

        state = load_checkpoint(checkpoint)
        final = load_checkpoint(last_path)
        try:
            checked_config(state, config)
            checked_config(final, config)
        except ValueError as exc:
            errors.append(f"{row['run_id']}: {exc}")
            continue

        if (row.get('manifest_sha256') and state.get('manifest_sha256') != row['manifest_sha256']
                or meta.get('manifest_sha256') != state.get('manifest_sha256')):
            errors.append(f"{row['run_id']}: manifest SHA-256 differs from locked registry")
            continue
        if (final['epoch'] != config['training']['epochs']
                or [h['epoch'] for h in final['history']] != list(range(1, final['epoch'] + 1))):
            errors.append(f"{row['run_id']}: incomplete training history")
            continue

        winner = max(final['history'], key=lambda h: h['val_accuracy'])
        if (state['epoch'] != state['best_epoch']
                or winner['epoch'] != state['epoch']
                or winner['val_accuracy'] != state['best_val_accuracy']
                or (row.get('best_epoch') and state['best_epoch'] != int(row['best_epoch']))
                or (row.get('val_accuracy') and not math.isclose(
                    state['best_val_accuracy'], float(row['val_accuracy']), rel_tol=0, abs_tol=1e-12))):
            errors.append(f"{row['run_id']}: checkpoint does not match validation selection")
    return errors


def preflight_extension(root: Path = Path('.')) -> list[dict]:
    """Xác thực 36 checkpoint mở rộng mốc A+B khớp SHA-256, manifest, lịch sử 100 epoch và best_epoch."""
    rows = [
        r for r in load_runs(root / 'results/extension/registry/extension_registry.csv')
        if r['milestone'] in ('A', 'B')
    ]
    expected = {s.run_id for s in build_run_specs()}
    if len(rows) != 36 or {r['run_id'] for r in rows} != expected:
        raise ValueError('Expected exactly 36 approved extension runs')

    for row in rows:
        checkpoint = root / row['checkpoint_path']
        config = yaml.safe_load((root / row['config_path']).read_text(encoding='utf-8'))
        state = load_checkpoint(checkpoint)
        final = load_checkpoint(checkpoint.with_name('last.pt'))
        checked_config(state, config)
        checked_config(final, config)
        manifest = json.loads((root / row['manifest_path']).read_text(encoding='utf-8'))
        winner = max(final['history'], key=lambda h: h['val_accuracy'])
        if (sha256_file(checkpoint) != row['checkpoint_sha256']
                or sha256_file(checkpoint.with_name('last.pt')) != row['last_checkpoint_sha256']
                or manifest_digest(manifest) != row['manifest_sha256']
                or state['manifest_sha256'] != row['manifest_sha256']
                or state['epoch'] != int(row['best_epoch']) or winner['epoch'] != state['epoch']
                or final['epoch'] != config['training']['epochs'] or final['epoch'] != 100
                or [h['epoch'] for h in final['history']] != list(range(1, 101))
                or config['seed'] != int(row['train_seed'])
                or config['data']['split_seed'] != int(row['split_seed'])
                or str(config['data']['ratio']) != row['ratio']
                or config['data']['dataset'] != row['dataset']):
            raise ValueError(f'Failed approval preflight for {row["run_id"]}')
    return rows


def run_baseline_suite(registry_path: Path, out_dir: Path, device: str, execute: bool) -> None:
    """Chạy preflight và tùy chọn đánh giá tập test cho 18 mô hình baseline CIFAR-10."""
    selected = [r for r in load_runs(registry_path) if r['scope'] == 'main']
    errors = preflight_baseline(selected)
    print(json.dumps({'suite': 'baseline', 'selected': len(selected), 'errors': errors}, indent=2))
    if not execute:
        return
    if errors:
        raise ValueError('Resolve preflight errors before evaluating the selected checkpoints')
    if out_dir.exists():
        raise FileExistsError('Choose a new output directory to retain previous test evidence')

    results = []
    for row in selected:
        config_path = Path(row['config_path'].replace('\\', '/'))
        checkpoint = Path(row['checkpoint_path'].replace('\\', '/'))
        config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        evaluated = evaluate_checkpoint(checkpoint, config, split='test', device=device)
        results.append(build_run_row(config_path, checkpoint, evaluated, 'test', notes='locked_final'))

    out_dir.mkdir(parents=True)
    write_csv(out_dir / 'selected_registry.csv', selected, list(selected[0]))
    write_csv(out_dir / 'runs.csv', results, RUNS_CSV_FIELDNAMES)
    summary = []
    for model, ratio in sorted({(r['model'], r['ratio']) for r in results}):
        scores = [float(r['accuracy']) for r in results if (r['model'], r['ratio']) == (model, ratio)]
        avg, sd = mean_std(scores)
        summary.append(dict(
            model=model, ratio=ratio, split='test',
            n_seeds=len(scores), mean_accuracy=avg, std_accuracy=sd,
        ))
    write_csv(out_dir / 'summary.csv', summary, list(summary[0]))


def run_extension_suite(out_dir: Path, device: str, execute: bool) -> None:
    """Chạy preflight và tùy chọn đánh giá tập test cho 36 mô hình phần mở rộng."""
    rows = preflight_extension()
    print(json.dumps({'suite': 'extension', 'selected': len(rows), 'errors': []}, indent=2), flush=True)
    if not execute:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / 'selected_registry.csv'
    if lock.exists() and load_runs(lock) != rows:
        raise ValueError('The selected registry changed after test evaluation started')
    if not lock.exists():
        write_csv(lock, rows, list(rows[0]))

    runs = []
    for index, row in enumerate(rows, 1):
        path = out_dir / 'predictions' / (row['run_id'] + '.json')
        if path.exists():
            result = json.loads(path.read_text(encoding='utf-8'))
        else:
            config = yaml.safe_load(Path(row['config_path']).read_text(encoding='utf-8'))
            result = evaluate_checkpoint(Path(row['checkpoint_path']), config, split='test', device=device)
            result.update(
                checkpoint_sha256=row['checkpoint_sha256'],
                eval_device=device,
                evaluated_utc=datetime.now(timezone.utc).isoformat(),
                torch=str(torch.__version__),
                evaluation_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.partial')
            temporary.write_text(json.dumps(result) + '\n', encoding='utf-8')
            temporary.replace(path)

        ids, labels, preds, _ = checked_arrays(result)
        if (result['split'] != 'test' or result['dataset'] != row['dataset']
                or result['checkpoint_sha256'] != row['checkpoint_sha256']
                or result['manifest_sha256'] != row['manifest_sha256']
                or result['eval_device'] != device or result['ratio'] != row['ratio']
                or result['train_seed'] != int(row['train_seed'])
                or result['split_seed'] != int(row['split_seed'])
                or ids.tolist() != list(range(10000))
                or int((labels == preds).sum()) != result['correct']
                or result['total'] != 10000 or result['accuracy'] != result['correct'] / 10000):
            raise ValueError(f'Invalid test export for {row["run_id"]}')

        runs.append(dict(
            run_id=row['run_id'], dataset=row['dataset'], architecture=row['architecture'],
            ratio=row['ratio'], split='test', split_seed=row['split_seed'],
            train_seed=row['train_seed'], manifest_sha256=row['manifest_sha256'],
            checkpoint_sha256=row['checkpoint_sha256'], correct=result['correct'], total=10000,
            accuracy=result['accuracy'], device=device, predictions_path=path.as_posix(),
            predictions_sha256=sha256_file(path),
        ))
        print(f'[{index}/36] {row["run_id"]} {result["correct"]}/10000', flush=True)

    write_csv(out_dir / 'runs.csv', runs, list(runs[0]))
    summaries = []
    for dataset, arch, ratio in sorted({(r['dataset'], r['architecture'], r['ratio']) for r in runs}):
        scores = [r['accuracy'] for r in runs if (r['dataset'], r['architecture'], r['ratio']) == (dataset, arch, ratio)]
        summaries.append(dict(
            dataset=dataset, architecture=arch, ratio=ratio, split='test',
            n_seeds=len(scores), mean_accuracy=statistics.mean(scores), sample_sd=statistics.stdev(scores),
        ))
    write_csv(out_dir / 'summary.csv', summaries, list(summaries[0]))

    cifar100 = [r for r in runs if r['dataset'] == 'cifar100']
    effects = paired_effects(cifar100)
    write_csv(out_dir / 'rq1_effects_cifar100.csv', effects, list(effects[0]))

    hierarchy = json.loads(Path('results/splits/cifar100/hierarchy.json').read_text(encoding='utf-8'))
    by_key = {(r['ratio'], int(r['train_seed']), r['architecture']): r for r in cifar100}
    for ratio in ('0.10', '0.50', '1.00'):
        for seed in (42, 43, 44):
            vit, conv = (by_key[ratio, seed, m] for m in ('vit', 'vit_conv'))
            a, b = (json.loads(Path(r['predictions_path']).read_text(encoding='utf-8')) for r in (vit, conv))
            report = compare(a, b, hierarchy)
            report['models'] = {
                side: dict(run_id=r['run_id'], checkpoint_sha256=r['checkpoint_sha256'], correct=r['correct'])
                for side, r in [('first', vit), ('second', conv)]
            }
            (out_dir / f'cifar100_{ratio}_seed{seed}_paired.json').write_text(
                json.dumps(report, indent=2) + '\n', encoding='utf-8'
            )


def main() -> None:
    """Kiểm tra tiền điều kiện hoặc thực thi đánh giá tập test khi bật cờ --execute."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('baseline', 'extension'), default='baseline')
    parser.add_argument('--registry', type=Path, default=OUTPUT / 'checkpoint_registry.csv')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    if args.suite == 'baseline':
        target = args.out or Path('results/final_test')
        run_baseline_suite(args.registry, target, args.device, args.execute)
    else:
        target = args.out or Path('results/extension/test')
        run_extension_suite(target, args.device, args.execute)


if __name__ == '__main__':
    main()
