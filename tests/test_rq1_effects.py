import pytest

from scripts.rq1_effects import SEEDS, paired_effects
from scripts.summarize_seed_validation import check_correct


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


def test_seed42_cpu_pairs_use_clean_cpu_count_and_preserve_gpu_reference():
    row = dict(run_id='week2_vit_10_seed42', checkpoint_sha256='a' * 64, correct='2608')
    report = dict(eval_device='cpu', all_images=dict(both_correct=1989, first_only=618),
                  models={'first': dict(run_id=row['run_id'], checkpoint_sha256='a' * 64,
                                        registry_correct=2608)})
    check_correct(report, 'first', row, [2607, 2607, 2607])
    with pytest.raises(ValueError, match='CPU validation count'):
        check_correct(report, 'first', row, [2607, 2608, 2607])
    report['eval_device'] = 'cuda'
    with pytest.raises(ValueError, match='GPU count'):
        check_correct(report, 'first', row, [2607, 2607, 2607])
