"""Đo độ bền dịch chuyển không gian 1, 2, 4 pixel có đệm phản chiếu (reflect) trên tập validation."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import ToTensor

from src.checkpoint import load_checkpoint
from src.data import dataset_type, load_manifest, normalization, splits_directory, validate_manifest
from src.evaluate import checked_config
from src.train import factory


def translate(images, dx, dy):
    """Dịch batch tensor ảnh theo độ lệch (dx, dy) pixel với viền ngoài được đệm đối xứng reflect."""
    pad = max(abs(dx), abs(dy))
    if not pad:
        return images
    h, w = images.shape[-2:]
    padded = F.pad(images, (pad, pad, pad, pad), mode='reflect')
    return padded[..., pad - dy:pad - dy + h, pad - dx:pad - dx + w]


@torch.inference_mode()
def measure(checkpoint, device):
    """Đánh giá mức sụt giảm accuracy, tỷ lệ giữ nhãn dự đoán và giữ nhãn đúng qua 4 hướng dịch."""
    state = load_checkpoint(checkpoint)
    cfg = checked_config(state, state['config'])
    if state['epoch'] != state['best_epoch']:
        raise ValueError('Expected the selected best checkpoint')

    data = cfg['data']
    name = data.get('dataset', 'cifar10')
    manifest = load_manifest(data['split_seed'], data.get('splits_dir', splits_directory(name)))
    base = dataset_type(name)(data.get('root', 'data'), train=True, transform=ToTensor())
    validate_manifest(manifest, base.targets, data['split_seed'])
    loader = DataLoader(Subset(base, manifest['val_indices']), batch_size=data['batch_size'])

    model = factory(cfg['model']['factory'])(cfg).to(device).eval()
    model.load_state_dict(state['model'])
    mean, std = [torch.tensor(v, device=device).reshape(1, 3, 1, 1) for v in normalization(name)]

    counts = {p: dict(correct=0, unchanged=0, retained=0) for p in (1, 2, 4)}
    clean_correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        clean = model((images - mean) / std).argmax(1)
        mask = clean == labels
        clean_correct += int(mask.sum())
        total += len(labels)
        for p, row in counts.items():
            for dx, dy in ((p, 0), (-p, 0), (0, p), (0, -p)):
                pred = model((translate(images, dx, dy) - mean) / std).argmax(1)
                row['correct'] += int((pred == labels).sum())
                row['unchanged'] += int((pred == clean).sum())
                row['retained'] += int(((pred == labels) & mask).sum())

    for row in counts.values():
        row.update(
            accuracy=row['correct'] / (4 * total),
            consistency=row['unchanged'] / (4 * total),
            retention=row['retained'] / (4 * clean_correct) if clean_correct else None,
            drop_pp=100 * (clean_correct / total - row['correct'] / (4 * total)),
        )

    return dict(
        dataset=name,
        split='val',
        split_seed=data['split_seed'],
        train_seed=cfg['seed'],
        ratio=data['ratio'],
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        manifest_sha256=state['manifest_sha256'],
        device=device,
        model=cfg['model']['factory'],
        total=total,
        clean_correct=clean_correct,
        directions=4,
        padding='reflect',
        shifts=counts,
    )


def main():
    """Đo độ bền dịch chuyển của một checkpoint từ dòng lệnh và xuất kết quả ra JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()

    result = measure(args.checkpoint, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)


if __name__ == '__main__':
    main()
