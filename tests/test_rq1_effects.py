import pytest

from scripts.rq1_effects import SEEDS, paired_effects


def evaluations():
    for number, (split_seed, train_seed) in enumerate(sorted(SEEDS)):
        for ratio in (0.1, 1.0):
            for model in ('vit', 'vit_conv'):
                gain = (100 * number if ratio == 0.1 else 50) if model == 'vit_conv' else 0
                yield dict(dataset='cifar100', split='val', ratio=ratio, split_seed=split_seed,
                           train_seed=train_seed, architecture=model, manifest_sha256='a' * 64,
                           correct=3000 + gain, total=5000)


def test_paired_interaction_and_sample_sd():
    result = paired_effects(reversed(list(evaluations())))[-1]
    assert result['metric'] == 'interaction'
    assert [result[f'seed_{s}_pp'] for s in (42, 43, 44)] == [-1, 1, 3]
    assert (result['mean_pp'], result['sd_pp']) == (1, 2)


def test_reject_unpaired_or_mixed_manifest():
    rows = list(evaluations())
    with pytest.raises(ValueError, match='Missing paired'):
        paired_effects(rows[1:])
    rows[0]['manifest_sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='Manifest mismatch'):
        paired_effects(rows)
