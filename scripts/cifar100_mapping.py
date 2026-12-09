"""Derive the CIFAR-100 hierarchy from the checksum-verified official training labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import check_integrity


def derive_mapping(root):
    base = root / CIFAR100.base_folder
    train_name, train_md5 = CIFAR100.train_list[0]
    meta = CIFAR100.meta
    for name, md5 in [(train_name, train_md5), (meta['filename'], meta['md5'])]:
        if not check_integrity(str(base / name), md5):
            raise ValueError(f'Missing or invalid official CIFAR-100 file: {name}')
    with (base / train_name).open('rb') as stream:
        train = pickle.load(stream, encoding='latin1')
    with (base / meta['filename']).open('rb') as stream:
        names = pickle.load(stream, encoding='latin1')
    mapping = {}
    for fine, coarse in zip(train['fine_labels'], train['coarse_labels'], strict=True):
        if mapping.setdefault(fine, coarse) != coarse:
            raise ValueError(f'Conflicting coarse labels for fine class {fine}')
    if set(mapping) != set(range(100)) or Counter(mapping.values()) != dict.fromkeys(range(20), 5):
        raise ValueError('Invalid official hierarchy')
    return dict(classes=names['fine_label_names'], coarse_classes=names['coarse_label_names'],
                fine_to_coarse=[mapping[i] for i in range(100)], train_md5=train_md5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('results/splits/cifar100/hierarchy.json'))
    args = parser.parse_args()
    hierarchy = derive_mapping(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(hierarchy, indent=2) + '\n', encoding='utf-8')
