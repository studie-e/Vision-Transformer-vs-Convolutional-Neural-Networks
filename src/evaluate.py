"""Đánh giá checkpoint trên tập validation hoặc test, xuất dự đoán từng ảnh và ghi nhận metadata lượt chạy."""

import argparse
import copy
import csv
import hashlib
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data import (
    CLASSES,
    build_test_loader,
    dataset_type,
    load_manifest,
    make_eval_transform,
    manifest_digest,
    splits_directory,
    validate_manifest,
)

RUNS_CSV_FIELDNAMES = [
    'run_id', 'model', 'ratio', 'split_seed', 'train_seed', 'protocol_id',
    'source_sha256', 'git_status', 'manifest_sha256', 'checkpoint_sha256',
    'params', 'config_path', 'commit', 'checkpoint_path',
    'split', 'accuracy', 'correct', 'total',
    'best_val_accuracy', 'best_epoch', 'global_step', 'checkpoint_step', 'checkpoint_epoch',
    'train_seconds_total', 'train_seconds_per_epoch',
    'notes', 'evaluated_utc',
]


def checked_config(state, config):
    """Đối chiếu cấu hình đánh giá và chữ ký manifest khớp tuyệt đối với trạng thái lưu trong checkpoint."""
    if state.get('config') != config:
        raise ValueError('Evaluation config differs from checkpoint config')
    if config['data']['factory'] != 'src.data:build_loaders':
        raise ValueError('Evaluator requires the main CIFAR-10 data factory')
    dataset = config['data'].get('dataset', 'cifar10')
    manifest = load_manifest(
        config['data']['split_seed'],
        config['data'].get('splits_dir', splits_directory(dataset)),
    )
    if manifest.get('dataset', 'cifar10') != dataset:
        raise ValueError('Dataset differs from manifest')
    if state.get('manifest_sha256') != manifest_digest(manifest):
        raise ValueError('Checkpoint manifest fingerprint is missing or changed')
    return state['config']


def protocol_id(config):
    """Tạo mã định danh công thức huấn luyện (bỏ qua seed và tỷ lệ dữ liệu) để gom nhóm thống kê."""
    recipe = copy.deepcopy(config)
    recipe.pop('seed', None)
    for key in ('split_seed', 'root', 'download', 'splits_dir', 'ratio'):
        recipe['data'].pop(key, None)
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def compute_accuracy(predictions, labels):
    """Tính độ chính xác top-1, số mẫu đúng và tổng số mẫu từ hai dãy nhãn một chiều."""
    preds = torch.as_tensor(predictions)
    lbls = torch.as_tensor(labels)
    if preds.shape != lbls.shape:
        raise ValueError(f'Kích thước không khớp: predictions={preds.shape}, labels={lbls.shape}')
    if preds.ndim != 1:
        raise ValueError('Expected one-dimensional class labels, not logits/probabilities')
    correct = int((preds == lbls).sum().item())
    total = int(lbls.numel())
    if total == 0:
        raise ValueError('Danh sách rỗng, không tính được accuracy')
    return {'accuracy': correct / total, 'correct': correct, 'total': total}


def evaluate_checkpoint(checkpoint_path, config, split='val', device='cpu'):
    """Nạp trọng số từ checkpoint và chạy suy luận trên tập val hoặc test."""
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checked_config(state, config)

    module_path, func_name = config['model']['factory'].split(':')
    build_fn = getattr(importlib.import_module(module_path), func_name)
    model = build_fn(config)
    model.load_state_dict(state['model'])
    model.to(device).eval()

    dataset = config['data'].get('dataset', 'cifar10')
    if split == 'val':
        manifest = load_manifest(
            config['data']['split_seed'],
            splits_dir=config['data'].get('splits_dir', splits_directory(dataset)),
        )
        val_indices = manifest['val_indices']
        base = dataset_type(dataset)(
            root=config['data'].get('root', 'data'),
            train=True,
            transform=make_eval_transform(dataset),
            download=config['data'].get('download', False),
        )
        validate_manifest(manifest, base.targets, config['data']['split_seed'])
        loader = DataLoader(
            Subset(base, val_indices),
            batch_size=config['data'].get('batch_size', 128),
            shuffle=False,
            num_workers=0,
        )
    elif split == 'test':
        loader = build_test_loader(config)
        base = loader.dataset
    else:
        raise ValueError(f"split phải là 'val' hoặc 'test', nhận được: {split!r}")

    all_preds, all_probs, all_labels = [], [], []
    expected_classes = 100 if dataset == 'cifar100' else 10
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            if logits.ndim != 2 or logits.shape[1] != expected_classes:
                raise ValueError('Checkpoint output differs from dataset class count')
            probs = nn.functional.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())
            all_labels.extend(labels.tolist())

    metrics = compute_accuracy(all_preds, all_labels)
    return {
        **metrics,
        'predictions': all_preds,
        'probabilities': all_probs,
        'labels': all_labels,
        'class_names': list(CLASSES if dataset == 'cifar10' else base.classes),
        'dataset': dataset,
        'split': split,
        'split_seed': config['data']['split_seed'],
        'train_seed': config['seed'],
        'ratio': config['data']['ratio'],
        'manifest_sha256': state['manifest_sha256'],
        'image_ids': list(val_indices) if split == 'val' else list(range(len(base))),
    }


def append_run(result_row, csv_path='results/runs.csv'):
    """Ghi nối thêm một bản ghi đánh giá vào CSV và chặn trùng lặp cùng cặp seed/giao thức."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    if not write_header:
        with path.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != RUNS_CSV_FIELDNAMES:
                raise ValueError('CSV schema mismatch; use a new output file')
            identity = ('model', 'ratio', 'split_seed', 'train_seed', 'protocol_id', 'split')
            for existing in reader:
                if all(str(existing[k]) == str(result_row[k]) for k in identity):
                    raise ValueError('Duplicate seed evaluation; use a separate CSV for reruns')

    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_CSV_FIELDNAMES, extrasaction='ignore')
        if write_header:
            writer.writeheader()
        writer.writerow({k: result_row.get(k, '') for k in RUNS_CSV_FIELDNAMES})
    return path


def build_run_row(config_path, checkpoint_path, eval_result, split, notes=''):
    """Tổng hợp một dòng metadata chuẩn hóa cho CSV từ checkpoint, metadata.json và kết quả đánh giá."""
    cfg_path = Path(config_path)
    ckpt_path = Path(checkpoint_path)
    config = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))

    run_dir = ckpt_path.parent
    meta_path = run_dir / 'metadata.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}

    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checked_config(state, config)
    if not meta or meta.get('config') != config:
        raise ValueError('Missing or inconsistent training metadata.json')

    last_path = run_dir / 'last.pt'
    final_state = torch.load(last_path, map_location='cpu', weights_only=True) if last_path.exists() else state
    checked_config(final_state, config)
    if final_state['global_step'] < state['global_step']:
        raise ValueError('last.pt is older than the evaluated checkpoint')

    history = final_state.get('history', [])
    avg_train_sec = (sum(r['train_seconds'] for r in history) / len(history)) if history else ''

    return {
        'run_id': run_dir.name,
        'model': config.get('model', {}).get('factory', ''),
        'ratio': f"{float(config['data']['ratio']):.2f}",
        'split_seed': config.get('data', {}).get('split_seed', ''),
        'train_seed': config.get('seed', ''),
        'protocol_id': hashlib.sha256((protocol_id(config) + meta['source_sha256']).encode()).hexdigest(),
        'source_sha256': meta['source_sha256'],
        'git_status': meta['git_status'],
        'manifest_sha256': state['manifest_sha256'],
        'checkpoint_sha256': hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        'params': meta.get('parameters', ''),
        'config_path': str(cfg_path),
        'commit': meta['commit'],
        'checkpoint_path': str(ckpt_path),
        'split': split,
        'accuracy': eval_result['accuracy'],
        'correct': eval_result['correct'],
        'total': eval_result['total'],
        'best_val_accuracy': state.get('best_val_accuracy', ''),
        'best_epoch': state.get('best_epoch', ''),
        'global_step': final_state.get('global_step', ''),
        'checkpoint_step': state.get('global_step', ''),
        'checkpoint_epoch': state.get('epoch', state.get('best_epoch', '')),
        'train_seconds_total': sum(r['train_seconds'] for r in history),
        'train_seconds_per_epoch': avg_train_sec,
        'notes': notes,
        'evaluated_utc': datetime.now(timezone.utc).isoformat(),
    }


def _verify_metric():
    """Kiểm tra nhanh hàm compute_accuracy trên các trường hợp mẫu biết sẵn kết quả."""
    assert compute_accuracy([0, 1, 2, 3, 4], [0, 1, 2, 9, 9]) == {
        'accuracy': 0.6, 'correct': 3, 'total': 5,
    }
    assert compute_accuracy([7, 3, 5], [7, 3, 5])['accuracy'] == 1.0
    assert compute_accuracy([0, 0, 0], [1, 2, 3])['accuracy'] == 0.0
    assert compute_accuracy(torch.tensor([1, 2]), torch.tensor([1, 0]))['correct'] == 1
    print('[OK] compute_accuracy verified.')
    return True


def main():
    """Chạy đánh giá checkpoint từ dòng lệnh và lưu kết quả ra CSV/JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--checkpoint')
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--out-csv', default='results/runs.csv')
    parser.add_argument('--notes', default='')
    parser.add_argument('--predictions')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()

    if args.verify:
        _verify_metric()
    elif args.config and args.checkpoint:
        config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
        result = evaluate_checkpoint(args.checkpoint, config, split=args.split, device=args.device)
        print(f'Accuracy ({args.split}): {result["accuracy"]:.4f} ({result["correct"]}/{result["total"]})')
        row = build_run_row(args.config, args.checkpoint, result, args.split, args.notes)
        path = append_run(row, csv_path=args.out_csv)
        pred_path = (
            Path(args.predictions)
            if args.predictions
            else Path(args.checkpoint).parent / f'predictions_{args.split}.json'
        )
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        pred_path.write_text(json.dumps(result), encoding='utf-8')
        print(f'Saved summary row to {path}')
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
