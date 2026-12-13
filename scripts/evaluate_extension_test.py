"""Evaluate the approved 36 extension checkpoints on the official test sets."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess

import torch
import yaml

from scripts.extension_registry import build_run_specs, sha256_file
from scripts.paired_extension import compare, checked_arrays
from scripts.reproduce_week4 import load_runs, write_csv
from scripts.rq1_effects import paired_effects
from src.checkpoint import load_checkpoint
from src.data import manifest_digest
from src.evaluate import checked_config, evaluate_checkpoint


def preflight():
    rows = [r for r in load_runs(Path('results/extension/registry/extension_registry.csv'))
            if r['milestone'] in ('A', 'B')]
    expected = {s.run_id for s in build_run_specs()}
    if len(rows) != 36 or {r['run_id'] for r in rows} != expected:
        raise ValueError('Expected exactly 36 approved extension runs')
    for row in rows:
        checkpoint = Path(row['checkpoint_path'])
        config = yaml.safe_load(Path(row['config_path']).read_text(encoding='utf8'))
        state = load_checkpoint(checkpoint)
        final = load_checkpoint(checkpoint.with_name('last.pt'))
        checked_config(state, config)
        checked_config(final, config)
        manifest = json.loads(Path(row['manifest_path']).read_text(encoding='utf8'))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--out', type=Path, default=Path('results/extension/test'))
    args = parser.parse_args()
    rows = preflight()
    print('Preflight passed for 36 approved checkpoints', flush=True)
    if not args.execute:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    lock = args.out / 'selected_registry.csv'
    if lock.exists() and load_runs(lock) != rows:
        raise ValueError('The selected registry changed after test evaluation started')
    if not lock.exists():
        write_csv(lock, rows, list(rows[0]))
    runs = []
    for index, row in enumerate(rows, 1):
        path = args.out / 'predictions' / (row['run_id'] + '.json')
        if path.exists():
            result = json.loads(path.read_text(encoding='utf8'))
        else:
            config = yaml.safe_load(Path(row['config_path']).read_text(encoding='utf8'))
            result = evaluate_checkpoint(Path(row['checkpoint_path']), config, split='test', device=args.device)
            result.update(checkpoint_sha256=row['checkpoint_sha256'], eval_device=args.device,
                          evaluated_utc=datetime.now(timezone.utc).isoformat(),
                          torch=str(torch.__version__),
                          evaluation_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.partial')
            temporary.write_text(json.dumps(result) + '\n', encoding='utf8')
            temporary.replace(path)
        ids, labels, preds, _ = checked_arrays(result)
        if (result['split'] != 'test' or result['dataset'] != row['dataset']
                or result['checkpoint_sha256'] != row['checkpoint_sha256']
                or result['manifest_sha256'] != row['manifest_sha256']
                or result['eval_device'] != args.device or result['ratio'] != row['ratio']
                or result['train_seed'] != int(row['train_seed'])
                or result['split_seed'] != int(row['split_seed'])
                or ids.tolist() != list(range(10000))
                or int((labels == preds).sum()) != result['correct']
                or result['total'] != 10000 or result['accuracy'] != result['correct'] / 10000):
            raise ValueError(f'Invalid test export for {row["run_id"]}')
        runs.append(dict(run_id=row['run_id'], dataset=row['dataset'], architecture=row['architecture'],
                         ratio=row['ratio'], split='test', split_seed=row['split_seed'],
                         train_seed=row['train_seed'], manifest_sha256=row['manifest_sha256'],
                         checkpoint_sha256=row['checkpoint_sha256'], correct=result['correct'], total=10000,
                         accuracy=result['accuracy'], device=args.device, predictions_path=path.as_posix(),
                         predictions_sha256=sha256_file(path)))
        print(f'[{index}/36] {row["run_id"]} {result["correct"]}/10000', flush=True)
    write_csv(args.out / 'runs.csv', runs, list(runs[0]))
    summary = []
    for dataset, arch, ratio in sorted({(r['dataset'], r['architecture'], r['ratio']) for r in runs}):
        group = [r for r in runs if (r['dataset'], r['architecture'], r['ratio']) == (dataset, arch, ratio)]
        if len(group) != 3:
            raise ValueError('Expected three seeds per test summary')
        summary.append(dict(dataset=dataset, architecture=arch, ratio=ratio, split='test', n_seeds=3,
                            mean_accuracy=statistics.mean(r['accuracy'] for r in group),
                            sample_sd=statistics.stdev(r['accuracy'] for r in group)))
    write_csv(args.out / 'summary.csv', summary, list(summary[0]))
    cifar100 = [r for r in runs if r['dataset'] == 'cifar100']
    effects = paired_effects(cifar100)
    write_csv(args.out / 'rq1_effects_cifar100.csv', effects, list(effects[0]))
    hierarchy = json.loads(Path('results/splits/cifar100/hierarchy.json').read_text())
    for seed in (42, 43, 44):
        for ratio in ('0.10', '0.50', '1.00'):
            pair = [next(r for r in cifar100 if r['train_seed'] == str(seed)
                         and r['ratio'] == ratio and r['architecture'] == arch) for arch in ('vit', 'vit_conv')]
            report = compare(*(json.loads(Path(r['predictions_path']).read_text()) for r in pair), hierarchy)
            report['sources'] = pair
            (args.out / f'cifar100_{ratio}_seed{seed}_paired.json').write_text(
                json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
