"""Kiểm thử chia tập dữ liệu phân tầng, xác thực manifest, cây phân cấp CIFAR-100 và DataLoader."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
import yaml

from src.data import (
    _verify_splits,
    build_loaders,
    build_test_loader,
    load_manifest,
    make_eval_transform,
    make_splits,
    make_train_transform,
    manifest_digest,
    splits_directory,
    validate_manifest,
)


@pytest.mark.parametrize('seed', [2026, 2027, 2028])
def test_cifar10_manifest_sizes_disjointness_and_nesting(seed):
    """Kiểm tra mỗi manifest CIFAR-10 đủ 45.000 train / 5.000 val rời nhau và ba tập con lồng nhau."""
    manifest = load_manifest(seed, splits_dir=Path('results/splits'))
    train_idx = set(manifest['train_indices'])
    val_idx = set(manifest['val_indices'])
    sub10 = set(manifest['subsets']['0.10'])
    sub50 = set(manifest['subsets']['0.50'])
    sub100 = set(manifest['subsets']['1.00'])

    assert len(train_idx) == 45_000
    assert len(val_idx) == 5_000
    assert train_idx.isdisjoint(val_idx)
    assert len(sub10) == 4_500 and len(sub50) == 22_500 and len(sub100) == 45_000
    assert sub10 < sub50 < sub100 == train_idx


def test_corrupted_or_missing_manifests_are_rejected(tmp_path):
    """Đảm bảo validate_manifest chặn ngay khi chỉ số validation trùng sang tập train."""
    assert not _verify_splits(tmp_path)
    manifest = load_manifest(2026)
    manifest['val_indices'][0] = manifest['train_indices'][0]
    with pytest.raises(ValueError, match='overlap'):
        validate_manifest(manifest)


def test_cifar100_manifests_and_superclass_hierarchy():
    """Đối chiếu 3 manifest CIFAR-100 (45 ảnh/lớp ở mức 10%) khớp với bảng phân cấp 20 superclass."""
    hierarchy = json.loads(Path('results/splits/cifar100/hierarchy.json').read_text(encoding='utf-8'))
    assert np.bincount(hierarchy['fine_to_coarse']).tolist() == [5] * 20
    assert len(set(hierarchy['coarse_classes'])) == 20

    for seed in (2026, 2027, 2028):
        manifest = load_manifest(seed, splits_directory('cifar100'))
        assert manifest['dataset'] == 'cifar100'
        assert manifest['classes'] == hierarchy['classes']
        assert set(manifest['stats']['subsets']['0.10']['per_class'].values()) == {45}
        assert manifest_digest(manifest) != manifest_digest(load_manifest(seed))


def test_image_transforms_return_float32_rgb_tensors():
    """Kiểm tra phép biến đổi ảnh train và eval luôn trả về tensor float32 kích thước (3, 32, 32)."""
    image = Image.new('RGB', (32, 32), color=(128, 128, 128))
    train_tensor = make_train_transform()(image)
    eval_tensor = make_eval_transform()(image)
    assert train_tensor.shape == (3, 32, 32) and train_tensor.dtype == torch.float32
    assert eval_tensor.shape == (3, 32, 32) and eval_tensor.dtype == torch.float32


def test_cifar10_loaders_and_deterministic_split_regeneration():
    """Xác minh DataLoader trên dữ liệu CIFAR-10 thật và khả năng tái tạo khớp tuyệt đối các manifest."""
    if not Path('data/cifar-10-batches-py/data_batch_1').exists():
        pytest.skip('Official CIFAR-10 data not present locally')
    config = yaml.safe_load(Path('configs/baseline/resnet_10_seed42.yaml').read_text(encoding='utf-8'))
    train_loader, val_loader = build_loaders(config)
    test_loader = build_test_loader(config)

    assert len(train_loader.dataset) == 4_500
    assert len(val_loader.dataset) == 5_000
    assert len(test_loader.dataset) == 10_000
    images, labels = next(iter(train_loader))
    assert images.shape == (128, 3, 32, 32)
    assert labels.dtype == torch.int64 and 0 <= int(labels.min()) and int(labels.max()) < 10
    assert torch.equal(val_loader.dataset[0][0], val_loader.dataset[0][0])

    targets = train_loader.dataset.dataset.targets
    for seed in (2026, 2027, 2028):
        manifest = load_manifest(seed)
        validate_manifest(manifest, targets, seed)
        regenerated = make_splits(seed)
        for key in ('train_indices', 'val_indices', 'subsets'):
            assert manifest[key] == regenerated[key]
