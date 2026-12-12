"""Summarize the pre-extension CIFAR-10 validation evidence across all three seeds."""
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path('results/extension')
    with (root / 'cifar10_baseline50_class_errors.csv').open(newline='') as stream:
        classes = list(csv.DictReader(stream))
    reports = {}
    for path in (root / 'robustness').glob('*.json'):
        report = json.loads(path.read_text())
        if report['dataset'] != 'cifar10' or report['model'] != 'src.models.vit:build_model':
            continue
        key = round(float(report['ratio']) * 100), report['train_seed']
        if key in reports or key[0] not in (10, 100) or key[1] not in (42, 43, 44):
            raise ValueError(f'Unexpected baseline: {path}')
        reports[key] = report
    def summarize(values):
        return dict(mean_pp=statistics.mean(values), sd_pp=statistics.stdev(values), per_seed_pp=values)
    gaps = {}
    for name in sorted({r['class_name'] for r in classes}):
        group = sorted((r for r in classes if r['class_name'] == name), key=lambda r: int(r['train_seed']))
        if [int(r['train_seed']) for r in group] != [42, 43, 44]:
            raise ValueError(f'Incomplete class: {name}')
        gaps[name] = summarize([float(r['resnet_minus_vit_pp']) for r in group])
    shifts = {str(r): {str(p): summarize([reports[r, s]['shifts'][str(p)]['drop_pp'] for s in (42, 43, 44)])
                       for p in (1, 2, 4)} for r in (10, 100)}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    names = sorted(gaps, key=lambda c: gaps[c]['mean_pp'])
    left.barh(names, [gaps[c]['mean_pp'] for c in names], xerr=[gaps[c]['sd_pp'] for c in names])
    left.set(xlabel='ResNet minus ViT accuracy (pp)', title='CIFAR-10 validation | 50% train')
    for ratio, group in shifts.items():
        right.errorbar([1, 2, 4], [v['mean_pp'] for v in group.values()],
                       yerr=[v['sd_pp'] for v in group.values()], marker='o', label=f'{ratio}% train')
    right.axhline(0, color='grey', linewidth=0.7)
    right.set(xlabel='Translation (pixels)', ylabel='Clean minus translated accuracy (pp)',
              xticks=[1, 2, 4], title='ViT | four directions, reflect padding')
    right.legend()
    fig.savefig(root / 'cifar10_baseline_analysis.png', dpi=150)
    plt.close(fig)
    (root / 'baseline_summary.json').write_text(json.dumps(
        dict(train_seeds=[42,43,44], split='val', resnet_minus_vit_50=gaps, vit_translation_drop=shifts),
        indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
