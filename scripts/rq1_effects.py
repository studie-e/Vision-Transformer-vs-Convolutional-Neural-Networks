"""Compute paired validation/test effects from one row per model and seed.

Input CSV columns: dataset, split, ratio, split_seed, train_seed, architecture,
manifest_sha256, correct, total. Supply main runs only.
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


SEEDS = {(2026, 42), (2027, 43), (2028, 44)}


def paired_effects(rows):
    pairs = defaultdict(dict)
    for row in rows:
        dataset, split = row['dataset'], row['split']
        ratio = float(row['ratio'])
        seed = int(row['split_seed']), int(row['train_seed'])
        model = row['architecture']
        correct, total = int(row['correct']), int(row['total'])
        if (dataset not in {'cifar10', 'cifar100'} or split not in {'val', 'test'}
                or seed not in SEEDS or ratio not in {0.1, 0.5, 1.0}
                or total != (5000 if split == 'val' else 10000) or not 0 <= correct <= total):
            raise ValueError(f'Invalid evaluation row: {dataset}, {split}, {ratio}, {seed}')
        group = pairs[dataset, split, seed, ratio]
        if model not in {'vit', 'vit_conv', 'resnet'} or model in group:
            raise ValueError(f'Unexpected or duplicate architecture: {model}')
        group[model] = correct, row['manifest_sha256']
    if not pairs:
        raise ValueError('No evaluation rows')
    effects = {}
    manifests = {}
    for (dataset, split, seed, ratio), group in sorted(pairs.items()):
        if not {'vit', 'vit_conv'} <= group.keys():
            raise ValueError(f'Missing paired ViT/ViT-Conv: {dataset}, {split}, {seed}, {ratio}')
        hashes = {entry[1] for entry in group.values()}
        digest = group['vit'][1]
        if (len(hashes) != 1 or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or manifests.setdefault((dataset, seed), digest) != digest):
            raise ValueError('Manifest mismatch')
        diff = group['vit_conv'][0] - group['vit'][0]
        effects[dataset, split, seed, ratio] = 100 * diff / (5000 if split == 'val' else 10000)
    results = []
    for dataset, split in sorted({k[:2] for k in effects}):
        ratios = sorted({k[3] for k in effects if k[:2] == (dataset, split)})
        if not {0.1, 1.0} <= set(ratios):
            raise ValueError('Both endpoint ratios are required for interaction')
        by_ratio = {}
        for ratio in ratios:
            if any((dataset, split, s, ratio) not in effects for s in SEEDS):
                raise ValueError('Incomplete seed group')
            by_ratio[ratio] = [effects[dataset, split, s, ratio] for s in sorted(SEEDS)]
        metrics = [(f'delta_{r:.2f}', values) for r, values in by_ratio.items()]
        metrics.append(('interaction', [a-b for a, b in zip(by_ratio[0.1], by_ratio[1.0], strict=True)]))
        for metric, values in metrics:
            results.append(dict(dataset=dataset, split=split, metric=metric,
                                **{f'seed_{s[1]}_pp': v for s,v in zip(sorted(SEEDS),values,strict=True)},
                                mean_pp=statistics.mean(values), sd_pp=statistics.stdev(values)))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.input.open(encoding='utf-8-sig', newline='') as stream:
        results = paired_effects(csv.DictReader(stream))
    with args.output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
