"""Summarize the three paired validation splits without pooling images across seeds."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from scripts.rq1_effects import SEEDS, paired_effects


ROOT = Path('results/extension')
OUT = ROOT / 'seed_validation'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(name, rows):
    path = OUT / name
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summary(values):
    if set(values) != {seed for _, seed in SEEDS}:
        raise ValueError('Expected the three paired seeds')
    return {**{f'seed_{s}': values[s] for s in sorted(values)},
            'mean': round(statistics.mean(values.values()), 6),
            'sample_sd': round(statistics.stdev(values.values()), 6)}


def validation_runs():
    source = read_rows(ROOT / 'registry/rq1_val_input.csv')
    registry = read_rows(ROOT / 'registry/extension_registry.csv')
    if len(source) != 54 or len(registry) != 54 or any(r['split'] != 'val' for r in source):
        raise ValueError('Expected 54 validation runs')
    by_run = {(r['dataset'], r['ratio'], int(r['train_seed']), r['architecture']): r for r in registry}
    for row in source:
        key = row['dataset'], row['ratio'], int(row['train_seed']), row['architecture']
        if key not in by_run or any(by_run[key][k] != v for k, v in row.items()):
            raise ValueError(f'RQ1 input differs from registry for {key}')
    return by_run, paired_effects(source)


def translation_rows():
    shifts = defaultdict(dict)
    expected = {(d, r, p) for d in ('cifar10', 'cifar100') for r in ('0.10', '1.00') for p in (1, 2, 4)}
    for _, seed in sorted(SEEDS):
        translations = read_rows(OUT / f'seed{seed}_translations.csv')
        for row in translations:
            key = row['dataset'], row['ratio'], int(row['pixels'])
            if int(row['train_seed']) != seed or int(row['total']) != 5000 or seed in shifts[key]:
                raise ValueError(f'Invalid translation row for {key}, seed {seed}')
            shifts[key][seed] = row
    if shifts.keys() != expected or any(len(group) != len(SEEDS) for group in shifts.values()):
        raise ValueError('Incomplete translation protocol')
    return shifts


def check_correct(report, side, row, clean_counts):
    model = report['models'][side]
    if (model['registry_correct'] != int(row['correct']) or model['run_id'] != row['run_id']
            or model['checkpoint_sha256'] != row['checkpoint_sha256']):
        raise ValueError(f'Stale registry reference for {row["run_id"]}')
    counts = report['all_images']
    correct = counts[side + '_only'] + counts['both_correct']
    # Legacy CPU re-evaluations can differ from GPU results on near ties.
    if report['eval_device'] == 'cpu':
        if any(correct != value for value in clean_counts):
            raise ValueError(f'CPU validation count differs for {row["run_id"]}')
    elif report['eval_device'] != 'cuda' or correct != int(row['correct']):
        raise ValueError(f'Unexpected device or GPU count for {row["run_id"]}')


def main():
    by_run, effects = validation_runs()
    shifts = translation_rows()
    paired, hierarchy, classes = [], [], defaultdict(dict)
    for split, seed in sorted(SEEDS):
        for dataset in ('cifar10', 'cifar100'):
            for ratio in ('0.10', '1.00'):
                path = OUT / f'{dataset}_{ratio}_seed{seed}_paired.json'
                report = json.loads(path.read_text(encoding='utf-8'))
                protocol = report['protocol']
                counts = report['all_images']
                vit, conv = (by_run[dataset, ratio, seed, model] for model in ('vit', 'vit_conv'))
                if (protocol != dict(dataset=dataset, ratio=ratio, train_seed=seed, split_seed=split,
                                     split='val', manifest_sha256=vit['manifest_sha256'])
                        or counts['total'] != 5000
                        or any(sum(item[k] for item in report['per_class'].values()) != count
                               for k, count in counts.items())):
                    raise ValueError(f'Invalid protocol or per-class counts in {path}')
                for side, arch, row in [('first', 'vit', vit), ('second', 'conv', conv)]:
                    clean = [int(shifts[dataset, ratio, p][seed][arch + '_clean_correct']) for p in (1, 2, 4)]
                    check_correct(report, side, row, clean)
                group = dict(dataset=dataset, ratio=ratio, train_seed=seed)
                paired.append(dict(**group, device=report['eval_device'], total=counts['total'],
                                   both_correct=counts['both_correct'], vit_only=counts['first_only'],
                                   conv_only=counts['second_only'], both_wrong=counts['both_wrong'],
                                   paired_delta_pp=(counts['second_only'] - counts['first_only']) / 50,
                                   registry_delta_pp=(int(conv['correct']) - int(vit['correct'])) / 50))
                for label, item in report['per_class'].items():
                    classes[dataset, ratio, label, item['total']][seed] = item['second_only'] - item['first_only']
                if dataset == 'cifar100':
                    for side, arch in [('first', 'vit'), ('second', 'vit_conv')]:
                        metrics = report[side]
                        errors = counts['total'] - counts['both_correct'] - counts[side + '_only']
                        if metrics['intra_errors'] + metrics['inter_errors'] != errors:
                            raise ValueError(f'Inconsistent hierarchy in {path}')
                        hierarchy.append(dict(**group, architecture=arch, total=5000, **metrics))

    per_class = [dict(dataset=d, ratio=r, label=label, images_per_seed=n, **summary(values))
                 for (d, r, label, n), values in sorted(classes.items())]
    robustness = []
    for (dataset, ratio, pixels), rows in sorted(shifts.items()):
        for field in ('vit_drop_pp', 'conv_drop_pp', 'conv_minus_vit_drop_pp', 'vit_consistency',
                      'conv_consistency', 'vit_retention', 'conv_retention'):
            values = {seed: float(row[field]) for seed, row in rows.items()}
            robustness.append(dict(dataset=dataset, ratio=ratio, pixels=pixels, metric=field, **summary(values)))
    write_rows('rq1_effects.csv', effects)
    write_rows('paired_counts.csv', paired)
    write_rows('hierarchy.csv', hierarchy)
    write_rows('class_net_correct.csv', per_class)
    write_rows('translation_summary.csv', robustness)


if __name__ == '__main__':
    main()
