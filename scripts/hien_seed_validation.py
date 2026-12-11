"""Export one seed's validation contrasts and paired endpoint errors from the registry."""
import argparse
import json
from pathlib import Path

import yaml

from scripts.extension_registry import REGISTRY_DIR, sha256_file
from scripts.paired_extension import compare
from scripts.reproduce_week4 import load_runs, write_csv
from scripts.validation_translations import measure
from src.evaluate import evaluate_checkpoint


def prediction_path(row):
    local = Path(row['predictions_path'])
    if local.is_file():
        return local
    return Path('results/extension/predictions') / (row['run_id'] + '.json')


def predictions(row, use_original):
    checkpoint = Path(row['checkpoint_path'])
    if sha256_file(checkpoint) != row['checkpoint_sha256']:
        raise ValueError(f'Checkpoint differs for {row["run_id"]}')
    if use_original:
        path = prediction_path(row)
        if sha256_file(path) != row['predictions_sha256']:
            raise ValueError(f'Prediction export differs for {row["run_id"]}')
        data = json.loads(path.read_text(encoding='utf-8'))
    else:
        config = yaml.safe_load(Path(row['config_path']).read_text(encoding='utf-8'))
        data = evaluate_checkpoint(checkpoint, config, split='val', device='cpu')
        data.update(checkpoint_sha256=row['checkpoint_sha256'], eval_device='cpu')
    if (data['checkpoint_sha256'] != row['checkpoint_sha256']
            or data['manifest_sha256'] != row['manifest_sha256']
            or int(row['total']) != data['total'] or data['split'] != 'val'):
        raise ValueError(f'Prediction provenance differs for {row["run_id"]}')
    return data


def translation_contrasts(vit, conv):
    measurements = []
    for row in (vit, conv):
        directory = Path('results/extension/robustness')
        directory.mkdir(exist_ok=True, parents=True)
        path = directory / (row['run_id'] + '.json')
        if path.is_file():
            value = json.loads(path.read_text(encoding='utf-8'))
        else:
            value = measure(Path(row['checkpoint_path']), 'cpu')
        if (value['checkpoint_sha256'] != row['checkpoint_sha256'] or value['device'] != 'cpu'
                or value['manifest_sha256'] != row['manifest_sha256'] or value['total'] != 5000
                or value['directions'] != 4 or value['padding'] != 'reflect' or value['split'] != 'val'):
            raise ValueError(f'Incompatible translation measurement for {row["run_id"]}')
        if not path.is_file():
            path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
        measurements.append(value)
    first, second = measurements
    shifts = [{int(k): v for k, v in m['shifts'].items()} for m in measurements]
    for pixels in (1, 2, 4):
        a, b = (values[pixels] for values in shifts)
        yield dict(dataset=vit['dataset'], train_seed=vit['train_seed'], ratio=vit['ratio'],
                   pixels=pixels, total=first['total'], vit_clean_correct=first['clean_correct'],
                   conv_clean_correct=second['clean_correct'], vit_drop_pp=round(a['drop_pp'], 4),
                   conv_drop_pp=round(b['drop_pp'], 4),
                   conv_minus_vit_drop_pp=round(b['drop_pp'] - a['drop_pp'], 4),
                   vit_consistency=a['consistency'], conv_consistency=b['consistency'],
                   vit_retention=a['retention'], conv_retention=b['retention'])


def export(seed, out, translations=False):
    out.mkdir(exist_ok=True, parents=True)
    sources = load_runs(REGISTRY_DIR / 'extension_registry.csv')
    rows = {(r['dataset'], r['ratio'], r['architecture']): r for r in sources
            if r['train_seed'] == str(seed) and r['split'] == 'val'}
    hierarchy = json.loads(Path('results/splits/cifar100/hierarchy.json').read_text(encoding='utf-8'))
    effects = []
    shifts = []
    for dataset in ('cifar10', 'cifar100'):
        delta = {}
        reference = rows[dataset, '0.10', 'vit']
        for ratio in ('0.10', '0.50', '1.00'):
            vit, conv = (rows[dataset, ratio, arch] for arch in ('vit', 'vit_conv'))
            if (not (reference['manifest_sha256'] == vit['manifest_sha256'] == conv['manifest_sha256'])
                    or not (reference['split_seed'] == vit['split_seed'] == conv['split_seed'])
                    or vit['total'] != conv['total']
                    or int(vit['total']) != 5000):
                raise ValueError(f'Incompatible registry rows for {dataset} {ratio}')
            delta[ratio] = (int(conv['correct']) - int(vit['correct'])) * 100 / 5000
            if ratio == '0.50':
                continue
            if translations:
                shifts.extend(translation_contrasts(vit, conv))
            pair = (vit, conv)
            original = all(r['predictions_path'] and prediction_path(r).is_file()
                           for r in pair) and vit['gpu'] == conv['gpu'] and vit['torch'] == conv['torch']
            a, b = (predictions(r, original) for r in pair)
            if a['eval_device'] != b['eval_device']:
                raise ValueError('Endpoint predictions used different evaluation devices')
            report = compare(a, b, hierarchy if dataset == 'cifar100' else None)
            counts = report['all_images']
            for label, per_class in report['per_class'].items():
                if per_class['total'] != 5000 // len(a['class_names']):
                    raise ValueError(f'Unexpected validation denominator for {label}')
            for side, only, pred, row in zip(('first', 'second'), ('first_only', 'second_only'),
                                             (a, b), pair, strict=True):
                correct = counts['both_correct'] + counts[only]
                if correct != pred['correct'] or (original and correct != int(row['correct'])):
                    raise ValueError(f'Paired accuracy mismatch for {row["run_id"]}')
                if dataset == 'cifar100':
                    strat = report[side]
                    if strat['intra_errors'] + strat['inter_errors'] != counts['total'] - correct:
                        raise ValueError('Hierarchy totals do not match fine errors')
            report['models'] = {side: dict(run_id=r['run_id'], checkpoint_sha256=r['checkpoint_sha256'],
                                           registry_correct=int(r['correct']))
                                for side, r in zip(('first', 'second'), pair, strict=True)}
            report['eval_device'] = a['eval_device']
            path = out / f'{dataset}_{ratio}_seed{seed}_paired.json'
            path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            print(path, flush=True)
        effects.append(dict(dataset=dataset, split='val', train_seed=seed, split_seed=vit['split_seed'],
                            manifest_sha256=vit['manifest_sha256'], delta_10_pp=delta['0.10'],
                            delta_50_pp=delta['0.50'], delta_100_pp=delta['1.00'],
                            interaction_pp=round(delta['0.10'] - delta['1.00'], 2)))
    write_csv(out / f'seed{seed}_effects.csv', effects, list(effects[0]))
    if translations:
        write_csv(out / f'seed{seed}_translations.csv', shifts, list(shifts[0]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, choices=(42, 43, 44))
    parser.add_argument('--out', type=Path, default=Path('results/extension/seed_validation'))
    parser.add_argument('--translations', action='store_true', help='Include CPU validation shifts at both endpoints')
    args = parser.parse_args()
    export(args.seed, args.out, args.translations)
