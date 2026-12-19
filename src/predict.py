"""Suy luận đơn ảnh 32x32 từ checkpoint đã lưu và xuất phân phối xác suất từng lớp."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from src.checkpoint import load_checkpoint
from src.data import CLASSES, load_manifest, make_eval_transform, splits_directory
from src.evaluate import checked_config
from src.train import factory


def main():
    """Nạp checkpoint, kiểm tra cấu hình và chạy dự đoán trên một ảnh RGB 32x32."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()

    state = load_checkpoint(args.checkpoint)
    config = checked_config(state, state['config'])
    data = config['data']
    dataset = data.get('dataset', 'cifar10')
    names = CLASSES if dataset == 'cifar10' else load_manifest(
        data['split_seed'], data.get('splits_dir', splits_directory(dataset)))['classes']

    model = factory(config['model']['factory'])(config)
    model.load_state_dict(state['model'])
    model.to(args.device).eval()

    with Image.open(args.image) as original:
        rgb = original.convert('RGB')
        if rgb.size != (32, 32):
            raise ValueError('Expected a 32x32 image, matching the CIFAR-10 input protocol')
        tensor = make_eval_transform(dataset)(rgb).unsqueeze(0).to(args.device)

    with torch.inference_mode():
        probabilities = model(tensor).softmax(1)[0].cpu().tolist()
    label = max(range(len(probabilities)), key=probabilities.__getitem__)
    result = dict(
        label=label,
        class_name=names[label],
        probabilities=dict(zip(names, probabilities, strict=True)),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        device=args.device,
    )
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
