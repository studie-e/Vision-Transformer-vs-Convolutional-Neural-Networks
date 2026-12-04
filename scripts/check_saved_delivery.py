# Người phụ trách: Hiền (đối chiếu bằng chứng validation, test đã khóa và dự đoán ghép cặp đã lưu).
"""Cross-check the committed delivery without running training or test inference."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.reproduce_week4 import collect, load_runs
from scripts.week4_tables import check_test, check_validation, generate_tables


def main():
    records, issues, registry = collect(require_swin=True)
    if len(records) != 28 or issues:
        raise ValueError(f'Validation logs need review: {issues}')
    validation, _ = check_validation()
    test, _ = check_test()
    generated = Path('tmp/saved_delivery_tables')
    generate_tables(out_dir=generated)
    for path in generated.glob('*.tex'):
        if path.read_bytes() != (Path('results/minh_week4') / path.name).read_bytes():
            raise ValueError(f'Generated table differs from report source: {path.name}')
    paired = Path('results/minh_week4/paired')
    groups = ('both_correct', 'vit_only_wrong', 'resnet_only_wrong', 'both_wrong')
    paired_results = {}
    for seed, split_seed in ((42, 2026), (43, 2027), (44, 2028)):
        stem = f'd50_s{seed}'
        errors = load_runs(paired / f'{stem}_errors.csv')
        manifest = json.loads(Path(f'results/splits/split_seed{split_seed}_manifest.json').read_text())
        if len(errors) != 5000 or [int(r['index']) for r in errors] != manifest['val_indices']:
            raise ValueError(f'Paired image order differs for {stem}')
        counts = Counter()
        confusion = {arch: [[0] * 10 for _ in range(10)] for arch in ('vit', 'resnet')}
        for row in errors:
            label, vit, resnet = (int(row[k]) for k in ('label', 'vit', 'resnet'))
            group = ('both_correct' if vit == label and resnet == label else
                     'vit_only_wrong' if vit != label and resnet == label else
                     'resnet_only_wrong' if vit == label and resnet != label else 'both_wrong')
            if row['group'] != group or not all(0 <= x < 10 for x in (label, vit, resnet)):
                raise ValueError(f'Paired labels/groups differ for {stem}')
            counts[group] += 1
            confusion['vit'][label][vit] += 1
            confusion['resnet'][label][resnet] += 1
        expected_counts = json.loads((paired / f'{stem}_error_counts.json').read_text())
        if {g: counts[g] for g in groups} != expected_counts:
            raise ValueError(f'Paired group counts differ for {stem}')
        provenance = json.loads((paired / f'{stem}_provenance.json').read_text())
        for arch in ('vit', 'resnet'):
            run = next(r for r in records if r['scope'] == 'main'
                       and r['architecture'] == arch and r['ratio'] == '0.50'
                       and int(r['train_seed']) == seed)
            if (sum(confusion[arch][i][i] for i in range(10)) != int(run['correct'])
                    or provenance[arch]['checkpoint_sha256'] != run['checkpoint_sha256']):
                raise ValueError(f'Paired predictions/provenance differ from validation for {stem}/{arch}')
            with (paired / f'{stem}_{arch}_confusion.csv').open() as stream:
                actual = [[int(x) for x in line.strip().split(',')] for line in stream]
            if actual != confusion[arch]:
                raise ValueError(f'Confusion matrix differs for {stem}/{arch}')
        paired_results[stem] = dict(counts)
    result = dict(
        reviewed_date='2026-12-02', validation_records=28, validation_issues=0,
        validation_groups=len(validation), test_groups=len(test), test_records=18,
        paired_images_checked=15000, paired_counts=paired_results,
        generated_tables_match=True,
        local_main_checkpoints=sum(r['scope'] == 'main' and r['checkpoint_present'] for r in registry),
        evidence_origin='committed logs, test registry, predictions and producer verification',
        test_inference_repeated=False,
        source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                       ('results/final_test/runs.csv', 'results/final_test/selected_registry.csv',
                        'results/hien_week4/per_seed.csv')})
    Path('results/hien_week4/saved_delivery_review.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
