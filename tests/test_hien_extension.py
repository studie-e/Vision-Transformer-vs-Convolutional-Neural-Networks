import numpy as np
import pytest
import torch

from scripts.paired_extension import compare
from scripts.validation_translations import translate
from src import data


def test_reflect_translation_pixel_direction():
    x = torch.arange(9).reshape(1, 1, 3, 3).float()
    assert translate(x, 1, 0)[0, 0, 0].tolist() == [1, 0, 1]
    assert translate(x, 0, -1)[0, 0, :, 0].tolist() == [3, 6, 3]


def test_pairing_by_id_and_hierarchy():
    # Predictions move from a within-superclass error to a between-superclass error.
    names = [str(i) for i in range(100)]
    first = dict(dataset='cifar100', split='val', train_seed=44, split_seed=2028,
                 ratio='0.10', manifest_sha256='a' * 64, class_names=names,
                 image_ids=[100, 20], labels=[0, 7], predictions=[1, 7],
                 probabilities=np.eye(100)[[1, 7]].tolist())
    second = dict(first, image_ids=[20, 100], labels=[7, 0], predictions=[30, 0],
                  probabilities=np.eye(100)[[30, 0]].tolist())
    result = compare(first, second, dict(classes=names, fine_to_coarse=np.repeat(np.arange(20), 5)))
    assert result['all_images'] == dict(total=2, both_correct=0, both_wrong=0, first_only=1, second_only=1)
    assert (result['first']['intra_errors'], result['second']['inter_errors']) == (1, 1)
    second['labels'] = [6, 0]
    with pytest.raises(ValueError, match='labels differ'):
        compare(first, second)


def test_cifar100_nested_real_manifest_and_hierarchy():
    import json
    from pathlib import Path
    hierarchy = json.loads(Path('results/splits/cifar100/hierarchy.json').read_text())
    assert np.bincount(hierarchy['fine_to_coarse']).tolist() == [5] * 20
    assert len(set(hierarchy['coarse_classes'])) == 20
    for seed in (2026, 2027, 2028):
        manifest = data.load_manifest(seed, data.splits_directory('cifar100'))
        assert manifest['classes'] == hierarchy['classes']
        assert manifest['dataset'] == 'cifar100'
        assert set(manifest['stats']['subsets']['0.10']['per_class'].values()) == {45}
        assert data.manifest_digest(manifest) != data.manifest_digest(data.load_manifest(seed))
