"""Chia phân tầng CIFAR-10/CIFAR-100 thành train/validation lồng nhau, kiểm tra manifest và dựng DataLoader."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CLASSES = (
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
)
NUM_CLASSES = 10

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
RATIOS = (0.10, 0.50, 1.00)


def dataset_type(name):
    """Ánh xạ tên bộ dữ liệu sang lớp CIFAR tương ứng của torchvision."""
    return {'cifar10': datasets.CIFAR10, 'cifar100': datasets.CIFAR100}[name]


def splits_directory(name):
    """Trả về thư mục mặc định chứa các tệp manifest chia tập."""
    return {'cifar10': 'results/splits', 'cifar100': 'results/splits/cifar100'}[name]


def normalization(name):
    """Lấy cặp hằng số (mean, std) chuẩn hóa 3 kênh màu theo bộ dữ liệu."""
    return {
        'cifar10': (CIFAR10_MEAN, CIFAR10_STD),
        'cifar100': ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    }[name]


def make_train_transform(dataset='cifar10'):
    """Tạo chuỗi tiền xử lý ảnh train gồm cắt ngẫu nhiên đệm 4px, lật ngang và chuẩn hóa."""
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*normalization(dataset)),
    ])


def make_eval_transform(dataset='cifar10'):
    """Tạo chuỗi tiền xử lý xác định cho validation và test (không augmentation)."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(*normalization(dataset)),
    ])


def _stratified_indices(targets, n_per_class, rng, num_classes=10):
    """Rút ngẫu nhiên đúng n_per_class chỉ số ảnh cho mỗi lớp bằng bộ sinh rng."""
    class_indices = [[] for _ in range(num_classes)]
    for idx, label in enumerate(targets):
        class_indices[int(label)].append(idx)

    selected = []
    for cls_idx in range(num_classes):
        pool = class_indices[cls_idx]
        if n_per_class > len(pool):
            raise ValueError(f'Yêu cầu {n_per_class} ảnh lớp {cls_idx} nhưng chỉ có {len(pool)}')
        perm = torch.randperm(len(pool), generator=rng).tolist()
        selected.extend(pool[perm[i]] for i in range(n_per_class))
    return selected


def make_splits(split_seed, root='data', download=False, dataset='cifar10'):
    """Tách phân tầng 45.000 train / 5.000 val và tạo các tập con lồng nhau 10%, 50%, 100%."""
    base = dataset_type(dataset)(root=root, train=True, download=download)
    classes = CLASSES if dataset == 'cifar10' else tuple(base.classes)
    num_classes = len(classes)
    if len(base) != 50_000:
        raise ValueError(f'CIFAR train cần 50.000 ảnh; tìm thấy {len(base)}')

    rng = torch.Generator().manual_seed(split_seed)
    val_indices = _stratified_indices(
        base.targets,
        n_per_class=5000 // num_classes,
        rng=rng,
        num_classes=num_classes,
    )
    val_set = set(val_indices)
    train_indices = [i for i in range(len(base)) if i not in val_set]

    class_train = [[] for _ in range(num_classes)]
    for global_i in train_indices:
        class_train[base.targets[global_i]].append(global_i)

    ordered_per_class = []
    for cls in range(num_classes):
        perm = torch.randperm(len(class_train[cls]), generator=rng).tolist()
        ordered_per_class.append([class_train[cls][i] for i in perm])

    n_per_class = {
        '0.10': 4500 // num_classes,
        '0.50': 22500 // num_classes,
        '1.00': 45000 // num_classes,
    }
    subsets = {
        ratio_str: [idx for cls in range(num_classes) for idx in ordered_per_class[cls][:n]]
        for ratio_str, n in n_per_class.items()
    }

    def count_per_class(indices):
        counts = [0] * num_classes
        for i in indices:
            counts[base.targets[i]] += 1
        return dict(zip(classes, counts))

    stats = {
        'train_total': len(train_indices),
        'val_total': len(val_indices),
        'train_per_class': count_per_class(train_indices),
        'val_per_class': count_per_class(val_indices),
        'subsets': {
            r: {'total': len(idx), 'per_class': count_per_class(idx)}
            for r, idx in subsets.items()
        },
    }

    return {
        **({'dataset': dataset, 'classes': list(classes)} if dataset == 'cifar100' else {}),
        'train_indices': train_indices,
        'val_indices': val_indices,
        'subsets': subsets,
        'split_seed': split_seed,
        'stats': stats,
    }


def save_manifest(split_data, out_dir='results/splits'):
    """Ghi manifest chỉ số ảnh và tệp thống kê tóm tắt ra đĩa dưới dạng JSON."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    seed = split_data['split_seed']
    manifest_path = out / f'split_seed{seed}_manifest.json'
    stats_path = out / f'split_seed{seed}_stats.json'

    manifest_path.write_text(json.dumps(split_data, indent=2), encoding='utf-8')
    stats_path.write_text(json.dumps(split_data['stats'], indent=2), encoding='utf-8')
    return manifest_path


def load_manifest(split_seed, splits_dir='results/splits'):
    """Đọc và xác thực manifest chia tập theo split_seed."""
    path = Path(splits_dir) / f'split_seed{split_seed}_manifest.json'
    if not path.exists():
        raise FileNotFoundError(
            f'Manifest không tồn tại: {path}\n'
            f'Chạy: python -m src.data --generate để tạo split.'
        )
    manifest = json.loads(path.read_text(encoding='utf-8'))
    validate_manifest(manifest, split_seed=split_seed)
    return manifest


def validate_manifest(m, targets=None, split_seed=None):
    """Kiểm tra kích thước, tính rời rạc train/val, thứ tự lồng nhau và cân bằng lớp của manifest."""
    if split_seed is not None and m['split_seed'] != split_seed:
        raise ValueError('Manifest split_seed mismatch')
    classes = m.get('classes', CLASSES)
    num_classes = {'cifar10': 10, 'cifar100': 100}[m.get('dataset', 'cifar10')]
    if len(classes) != num_classes or len(set(classes)) != num_classes:
        raise ValueError('Invalid manifest classes')

    groups = {'train': m['train_indices'], 'val': m['val_indices'], **m['subsets']}
    sizes = {'train': 45000, 'val': 5000, '0.10': 4500, '0.50': 22500, '1.00': 45000}
    for name, size in sizes.items():
        idx = groups[name]
        if len(idx) != size or len(set(idx)) != size:
            raise ValueError(f'{name}: wrong size or duplicate indices')
        if any(type(i) is not int or not 0 <= i < 50000 for i in idx):
            raise ValueError(f'{name}: invalid index')
        if targets is not None:
            counts = Counter(int(targets[i]) for i in idx)
            if counts != {c: size // num_classes for c in range(num_classes)}:
                raise ValueError(f'{name}: not stratified against actual labels')

    train, val = set(groups['train']), set(groups['val'])
    if train & val or train | val != set(range(50000)):
        raise ValueError('Train/validation overlap or incomplete coverage')
    if not set(groups['0.10']) <= set(groups['0.50']) <= set(groups['1.00']) == train:
        raise ValueError('Subsets are not nested within training data')

    expected_stats = {
        'train_total': 45000,
        'val_total': 5000,
        'train_per_class': dict.fromkeys(classes, 45000 // num_classes),
        'val_per_class': dict.fromkeys(classes, 5000 // num_classes),
        'subsets': {
            r: {'total': sizes[r], 'per_class': dict.fromkeys(classes, sizes[r] // num_classes)}
            for r in ('0.10', '0.50', '1.00')
        },
    }
    if m['stats'] != expected_stats:
        raise ValueError('Manifest statistics differ from the required split sizes')
    return True


def manifest_digest(manifest):
    """Tính mã băm SHA-256 chuẩn hóa từ nội dung manifest."""
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def build_loaders(config):
    """Dựng cặp (train_loader, val_loader) gắn kèm chữ ký manifest_sha256 từ cấu hình YAML."""
    data_cfg = config['data']
    dataset = data_cfg.get('dataset', 'cifar10')
    root = data_cfg.get('root', 'data')
    download = data_cfg.get('download', False)
    split_seed = data_cfg['split_seed']
    ratio = f"{float(data_cfg['ratio']):.2f}"
    batch_size = data_cfg.get('batch_size', 128)
    splits_dir = data_cfg.get('splits_dir', splits_directory(dataset))
    train_seed = config['seed']

    manifest = load_manifest(split_seed, splits_dir)
    if manifest.get('dataset', 'cifar10') != dataset:
        raise ValueError('Dataset differs from manifest')
    if ratio not in manifest['subsets']:
        raise ValueError(f'Tỷ lệ {ratio} không có trong manifest; hợp lệ: {list(manifest["subsets"])}')

    train_base = dataset_type(dataset)(
        root=root, train=True, transform=make_train_transform(dataset), download=download
    )
    val_base = dataset_type(dataset)(
        root=root, train=True, transform=make_eval_transform(dataset), download=download
    )
    validate_manifest(manifest, train_base.targets, split_seed)
    if dataset == 'cifar100' and list(train_base.classes) != manifest['classes']:
        raise ValueError('Manifest class names differ from CIFAR-100')

    train_ds = Subset(train_base, manifest['subsets'][ratio])
    val_ds = Subset(val_base, manifest['val_indices'])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(train_seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(train_seed + 1),
    )
    train_loader.manifest_sha256 = val_loader.manifest_sha256 = manifest_digest(manifest)
    return train_loader, val_loader


def build_test_loader(config):
    """Dựng DataLoader cho tập test chính thức 10.000 ảnh."""
    data_cfg = config['data']
    dataset = data_cfg.get('dataset', 'cifar10')
    root = data_cfg.get('root', 'data')
    download = data_cfg.get('download', False)
    batch_size = data_cfg.get('batch_size', 128)

    test_ds = dataset_type(dataset)(
        root=root, train=False, transform=make_eval_transform(dataset), download=download
    )
    if len(test_ds) != 10_000:
        raise ValueError(f'CIFAR test cần 10.000 ảnh; tìm thấy {len(test_ds)}')
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)


def _verify_splits(splits_dir='results/splits', seeds=(2026, 2027, 2028), targets=None, dataset='cifar10'):
    """Kiểm tra hàng loạt các tệp manifest đã lưu trên đĩa cho toàn bộ danh sách seed."""
    all_ok = True
    for seed in seeds:
        path = Path(splits_dir) / f'split_seed{seed}_manifest.json'
        if not path.exists():
            print(f'[FAIL] Missing manifest seed={seed}')
            all_ok = False
            continue
        m = json.loads(path.read_text(encoding='utf-8'))
        try:
            if m.get('dataset', 'cifar10') != dataset:
                raise ValueError('Unexpected dataset')
            validate_manifest(m, targets, seed)
        except (ValueError, KeyError, TypeError) as error:
            print(f'[FAIL] seed={seed}: {error}')
            all_ok = False
            continue
        s = m['stats']
        subset_info = [f'{r}:{s["subsets"][r]["total"]}' for r in s['subsets']]
        print(f'[OK]   seed={seed}: train={s["train_total"]}, val={s["val_total"]}, subsets={subset_info}')
    return all_ok


def main():
    """Sinh mới hoặc kiểm tra các tệp manifest chia tập CIFAR-10/CIFAR-100."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('cifar10', 'cifar100'), default='cifar10')
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--root', default='data')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--verify-labels', action='store_true')
    parser.add_argument('--splits-dir', default=None)
    args = parser.parse_args()

    args.splits_dir = args.splits_dir or splits_directory(args.dataset)
    if args.generate:
        for seed in (2026, 2027, 2028):
            split_data = make_splits(
                split_seed=seed, root=args.root, download=args.download, dataset=args.dataset
            )
            path = save_manifest(split_data, out_dir=args.splits_dir)
            s = split_data['stats']
            print(f'Saved {path} (train={s["train_total"]}, val={s["val_total"]})')

    if args.verify:
        targets = (
            dataset_type(args.dataset)(root=args.root, train=True, download=args.download).targets
            if args.verify_labels else None
        )
        ok = _verify_splits(splits_dir=args.splits_dir, targets=targets, dataset=args.dataset)
        sys.exit(0 if ok else 1)

    if not args.generate and not args.verify:
        parser.print_help()


if __name__ == '__main__':
    main()
