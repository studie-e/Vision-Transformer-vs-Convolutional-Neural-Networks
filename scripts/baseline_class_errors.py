"""Recompute CIFAR-10 paired class errors at 50% from the audited validation exports."""
import csv
from pathlib import Path

from scripts.reproduce_week4 import load_runs
from src.data import CLASSES, load_manifest
from torchvision.datasets import CIFAR10


def main():
    targets = CIFAR10('data', train=True).targets
    output = []
    for seed in (42, 43, 44):
        rows = load_runs(Path(f'results/minh_week4/paired/d50_s{seed}_errors.csv'))
        ids = load_manifest(seed + 1984)['val_indices']
        if [int(r['index']) for r in rows] != ids or any(int(r['label']) != targets[i] for r, i in zip(rows, ids)):
            raise ValueError('Prediction export does not match validation manifest and labels')
        for cls, name in enumerate(CLASSES):
            subset = [r for r in rows if int(r['label']) == cls]
            vit = sum(int(r['vit']) == cls for r in subset)
            res = sum(int(r['resnet']) == cls for r in subset)
            both = sum(int(r['vit']) == int(r['resnet']) == cls for r in subset)
            output.append(dict(train_seed=seed, split_seed=seed+1984, class_name=name,
                               total=len(subset), both_correct=both, vit_only=vit-both,
                               resnet_only=res-both, both_wrong=len(subset)-vit-res+both,
                               resnet_minus_vit_pp=100*(res-vit)/len(subset)))
    path = Path('results/extension/cifar10_baseline50_class_errors.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, output[0])
        writer.writeheader()
        writer.writerows(output)


if __name__ == '__main__':
    main()
