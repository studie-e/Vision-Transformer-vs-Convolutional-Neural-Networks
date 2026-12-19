"""Đếm số tham số mô hình từ cấu hình YAML và tùy chọn tìm độ rộng ResNet khớp ngân sách mục tiêu."""

import argparse
import json
from pathlib import Path

import yaml

from src.models.resnet import CifarResNet, count_parameters
from src.train import factory


def main():
    """Đọc cấu hình YAML để in số tham số và tùy chọn dò độ rộng kênh ResNet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/baseline/resnet_10_seed42.yaml')
    parser.add_argument('--target', type=int, help='Số tham số mục tiêu cần đối chiếu')
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    model = factory(config['model']['factory'])(config)
    print(json.dumps({
        'factory': config['model']['factory'],
        'parameters': count_parameters(model),
    }))

    if args.target is not None:
        if args.target <= 0:
            parser.error('--target must be positive')
        candidates = []
        for width in range(4, 129):
            parameters = count_parameters(CifarResNet(width=width))
            gap = abs(parameters - args.target) / max(parameters, args.target)
            candidates.append({'width': width, 'parameters': parameters, 'relative_gap': gap})
        best = min(candidates, key=lambda row: row['relative_gap'])
        print(json.dumps({**best, 'within_10_percent': best['relative_gap'] <= 0.10}))


if __name__ == '__main__':
    main()
