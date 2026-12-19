"""Phân tích ghép cặp theo từng ảnh, phân rã lỗi theo cây phân cấp CIFAR-100 và tổng hợp hiệu ứng RQ1/RQ2/RQ3."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import pickle
import statistics
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.datasets import CIFAR10, CIFAR100
from torchvision.datasets.utils import check_integrity
import yaml

from scripts.audit_baselines import OUTPUT, PAIRED_DIR, load_runs, write_csv
from scripts.extension_registry import REGISTRY_DIR, sha256_file
from scripts.spatial_robustness import measure
from src.data import CLASSES, load_manifest, make_eval_transform
from src.evaluate import evaluate_checkpoint
from src.train import factory
from src.visualize import inspect_run, save_figure

SEEDS = {(2026, 42), (2027, 43), (2028, 44)}


def derive_mapping(root: Path = Path('data')) -> dict:
    """Trích xuất bảng ánh xạ 100 lớp con sang 20 superclass từ dữ liệu nhị phân CIFAR-100 đã xác thực MD5."""
    base = Path(root) / CIFAR100.base_folder
    train_name, train_md5 = CIFAR100.train_list[0]
    meta = CIFAR100.meta
    for name, md5 in [(train_name, train_md5), (meta['filename'], meta['md5'])]:
        if not check_integrity(str(base / name), md5):
            raise ValueError(f'Missing or invalid official CIFAR-100 file: {name}')

    with (base / train_name).open('rb') as stream:
        train = pickle.load(stream, encoding='latin1')
    with (base / meta['filename']).open('rb') as stream:
        names = pickle.load(stream, encoding='latin1')

    mapping = {}
    for fine, coarse in zip(train['fine_labels'], train['coarse_labels'], strict=True):
        if mapping.setdefault(fine, coarse) != coarse:
            raise ValueError(f'Conflicting coarse labels for fine class {fine}')
    if set(mapping) != set(range(100)) or Counter(mapping.values()) != dict.fromkeys(range(20), 5):
        raise ValueError('Invalid official hierarchy')

    return dict(
        classes=names['fine_label_names'],
        coarse_classes=names['coarse_label_names'],
        fine_to_coarse=[mapping[i] for i in range(100)],
        train_md5=train_md5,
    )


def checked_arrays(result: dict):
    """Xác thực ID ảnh, nhãn, xác suất softmax của bản ghi dự đoán và sắp xếp theo ID tăng dần."""
    n = len(result['class_names'])
    ids, labels, pred = (np.asarray(result[k]) for k in ('image_ids', 'labels', 'predictions'))
    prob = np.asarray(result['probabilities'])
    if (not len(ids) or len(set(ids.tolist())) != len(ids) or ids.ndim != 1
            or not all(np.issubdtype(a.dtype, np.integer) for a in (ids, labels, pred))
            or labels.shape != ids.shape or pred.shape != ids.shape or prob.shape != (len(ids), n)
            or np.any(labels < 0) or np.any(labels >= n) or not np.isfinite(prob).all()
            or np.any(prob < 0) or not np.allclose(prob.sum(axis=1), 1, atol=1e-5)
            or not np.array_equal(pred, prob.argmax(axis=1))):
        raise ValueError('Invalid per-image predictions')
    order = ids.argsort()
    return ids[order], labels[order], pred[order], prob[order]


def hierarchy_metrics(truth, pred, probs, mapping) -> dict:
    """Tính accuracy top-1, top-5, accuracy cấp superclass và tách số lỗi trong/khác superclass."""
    wrong = pred != truth
    same = mapping[pred] == mapping[truth]
    coarse_probs = np.stack([probs[:, mapping == c].sum(axis=1) for c in range(20)], axis=1)
    top5 = np.argsort(-probs, axis=1, kind='stable')[:, :5]
    return dict(
        fine_accuracy=float((~wrong).mean()),
        top5=float((top5 == truth[:, None]).any(axis=1).mean()),
        intra_errors=int((wrong & same).sum()),
        inter_errors=int((~same).sum()),
        coarse_from_fine=float(same.mean()),
        coarse_from_probs=float((coarse_probs.argmax(1) == mapping[truth]).mean()),
    )


def compare(first: dict, second: dict, hierarchy: dict | None = None) -> dict:
    """Đối chiếu hai bản ghi suy luận trên cùng danh sách ảnh và đếm số mẫu đúng chung/riêng theo lớp."""
    keys = ('dataset', 'split', 'split_seed', 'train_seed', 'ratio', 'manifest_sha256', 'class_names')
    if any(first[k] != second[k] for k in keys):
        raise ValueError('Prediction protocols differ')
    ids, truth, a, pa = checked_arrays(first)
    ids2, truth2, b, pb = checked_arrays(second)
    if not np.array_equal(ids, ids2) or not np.array_equal(truth, truth2):
        raise ValueError('Image IDs or labels differ')

    def counts(mask):
        left = (a == truth)[mask]
        right = (b == truth)[mask]
        return dict(
            total=int(mask.sum()),
            both_correct=int((left & right).sum()),
            first_only=int((left & ~right).sum()),
            second_only=int((~left & right).sum()),
            both_wrong=int((~left & ~right).sum()),
        )

    report = dict(
        protocol={k: first[k] for k in keys if k != 'class_names'},
        all_images=counts(np.ones(len(ids), dtype=bool)),
        per_class={name: counts(truth == i) for i, name in enumerate(first['class_names'])},
    )
    if hierarchy is not None:
        mapping = np.asarray(hierarchy['fine_to_coarse'])
        if (first['dataset'] != 'cifar100' or first['class_names'] != hierarchy['classes']
                or mapping.shape != (100,) or not np.issubdtype(mapping.dtype, np.integer)
                or mapping.min() != 0 or mapping.max() != 19 or not np.all(np.bincount(mapping) == 5)):
            raise ValueError('Invalid hierarchy for these prediction files')
        for key, pred, probs in [('first', a, pa), ('second', b, pb)]:
            report[key] = hierarchy_metrics(truth, pred, probs, mapping)
    return report


def paired_effects(rows) -> list[dict]:
    """Tính hiệu số ghép cặp Δ (ViT-Conv trừ ViT) ở từng tỷ lệ dữ liệu và chỉ số tương tác I qua 3 seed."""
    pairs = defaultdict(dict)
    for row in rows:
        dataset, split = row['dataset'], row['split']
        ratio = float(row['ratio'])
        seed = int(row['split_seed']), int(row['train_seed'])
        model = row['architecture']
        correct, total = int(row['correct']), int(row['total'])
        if (dataset not in {'cifar10', 'cifar100'} or split not in {'val', 'test'}
                or seed not in SEEDS or ratio not in {0.1, 0.5, 1.0}
                or total != (5000 if split == 'val' else 10000) or not 0 <= correct <= total):
            raise ValueError(f'Invalid evaluation row: {dataset}, {split}, {ratio}, {seed}')
        group = pairs[dataset, split, seed, ratio]
        if model not in {'vit', 'vit_conv', 'resnet'} or model in group:
            raise ValueError(f'Unexpected or duplicate architecture: {model}')
        group[model] = correct, row['manifest_sha256']

    if not pairs:
        raise ValueError('No evaluation rows')

    effects = {}
    manifests = {}
    for (dataset, split, seed, ratio), group in sorted(pairs.items()):
        if not {'vit', 'vit_conv'} <= group.keys():
            raise ValueError(f'Missing paired ViT/ViT-Conv: {dataset}, {split}, {seed}, {ratio}')
        hashes = {entry[1] for entry in group.values()}
        digest = group['vit'][1]
        if (len(hashes) != 1 or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or manifests.setdefault((dataset, seed), digest) != digest):
            raise ValueError('Manifest mismatch')
        diff = group['vit_conv'][0] - group['vit'][0]
        effects[dataset, split, seed, ratio] = 100 * diff / (5000 if split == 'val' else 10000)

    results = []
    for dataset, split in sorted({k[:2] for k in effects}):
        ratios = sorted({k[3] for k in effects if k[:2] == (dataset, split)})
        if not {0.1, 1.0} <= set(ratios):
            raise ValueError('Both endpoint ratios are required for interaction')
        by_ratio = {}
        for ratio in ratios:
            if any((dataset, split, s, ratio) not in effects for s in SEEDS):
                raise ValueError('Incomplete seed group')
            by_ratio[ratio] = [effects[dataset, split, s, ratio] for s in sorted(SEEDS)]

        metrics = [(f'delta_{r:.2f}', values) for r, values in by_ratio.items()]
        metrics.append(('interaction', [a - b for a, b in zip(by_ratio[0.1], by_ratio[1.0], strict=True)]))
        for metric, values in metrics:
            results.append(dict(
                dataset=dataset,
                split=split,
                metric=metric,
                **{f'seed_{s[1]}_pp': v for s, v in zip(sorted(SEEDS), values, strict=True)},
                mean_pp=statistics.mean(values),
                sd_pp=statistics.stdev(values),
            ))
    return results


def fixed_positions(manifest: dict, targets) -> list[int]:
    """Lấy hai vị trí đầu tiên của mỗi lớp trong tập validation theo thứ tự chỉ số ảnh gốc CIFAR-10."""
    positions = {index: position for position, index in enumerate(manifest['val_indices'])}
    selected = []
    for label in range(10):
        indices = sorted(i for i in positions if targets[i] == label)[:2]
        selected.extend(positions[i] for i in indices)
    return selected


def paired_errors(vit, resnet, labels, indices) -> list[dict]:
    """Phân nhóm từng ảnh validation thành bốn trạng thái đúng/sai ghép cặp giữa ViT và ResNet."""
    if not (len(vit) == len(resnet) == len(labels) == len(indices)) or len(set(indices)) != len(indices):
        raise ValueError('Paired predictions must have equal length and unique indices')
    rows = []
    for index, label, v, r in zip(indices, labels, vit, resnet):
        group = (
            'both_correct' if v == label and r == label else
            'vit_only_wrong' if v != label and r == label else
            'resnet_only_wrong' if v == label and r != label else 'both_wrong'
        )
        rows.append(dict(index=index, label=label, vit=v, resnet=r, group=group))
    return rows


def export_pairs(directories: list[Path], output: Path = PAIRED_DIR) -> None:
    """Xuất bảng lỗi ghép cặp, ma trận nhầm lẫn và lưới attention 20 ảnh cố định cho cặp ViT/ResNet."""
    output.mkdir(parents=True, exist_ok=True)
    inspected = {}
    for directory in directories:
        config, result, row, _ = inspect_run(directory)
        key = row['ratio'], config['data']['split_seed'], config['seed']
        model = row['architecture']
        if model in inspected.setdefault(key, {}):
            raise ValueError('Duplicate model in checkpoint pair')
        inspected[key][model] = directory, config, result, row

    for (ratio, split_seed, train_seed), models in inspected.items():
        if set(models) != {'vit', 'resnet'}:
            raise ValueError('Provide both ViT and ResNet for each ratio and seed')
        vd, vc, vr, vrow = models['vit']
        _, _, rr, rrow = models['resnet']
        if vr['labels'] != rr['labels'] or vrow['manifest_sha256'] != rrow['manifest_sha256']:
            raise ValueError('Prediction labels or manifests differ')

        manifest = load_manifest(split_seed)
        raw = CIFAR10(vc['data']['root'], train=True, download=False)
        indices = manifest['val_indices']
        if vr['labels'] != [raw.targets[i] for i in indices]:
            raise ValueError('Prediction order differs from validation manifest')

        name = f'd{round(float(ratio) * 100)}_s{train_seed}'
        errors = paired_errors(vr['predictions'], rr['predictions'], vr['labels'], indices)
        write_csv(output / f'{name}_errors.csv', errors, list(errors[0]))
        counts = {
            group: sum(e['group'] == group for e in errors)
            for group in ('both_correct', 'vit_only_wrong', 'resnet_only_wrong', 'both_wrong')
        }
        (output / f'{name}_error_counts.json').write_text(json.dumps(counts, indent=2), encoding='utf-8')

        for architecture, result in (('vit', vr), ('resnet', rr)):
            confusion = np.zeros((10, 10), dtype=int)
            np.add.at(confusion, (result['labels'], result['predictions']), 1)
            np.savetxt(output / f'{name}_{architecture}_confusion.csv', confusion, delimiter=',', fmt='%d')

        examples = []
        for group in ('both_correct', 'vit_only_wrong', 'resnet_only_wrong', 'both_wrong'):
            examples.extend(sorted((e for e in errors if e['group'] == group), key=lambda e: e['index'])[:2])
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        for axis in axes.flat:
            axis.axis('off')
        for axis, example in zip(axes.flat, examples):
            axis.imshow(raw[example['index']][0])
            axis.set_title(
                f"{example['group']}\nid={example['index']} true={example['label']}\nViT={example['vit']} CNN={example['resnet']}",
                fontsize=8,
            )
        save_figure(fig, output / f'{name}_errors.png')

        selected = fixed_positions(manifest, raw.targets)
        model = factory(vc['model']['factory'])(vc)
        model.load_state_dict(torch.load(vd / 'best.pt', weights_only=True, map_location='cpu')['model'])
        device = vrow['evaluation_device']
        model.to(device).eval()

        fig, axes = plt.subplots(10, 2, figsize=(6, 24))
        transform = make_eval_transform()
        for axis, position in zip(axes.flat, selected):
            index = indices[position]
            original, label = raw[index]
            with torch.inference_mode():
                logits = model(transform(original).unsqueeze(0).to(device))
                if int(logits.argmax(1)) != vr['predictions'][position]:
                    raise ValueError('Attention prediction differs from evaluator')
                weights = model.get_attention_weights()[-1][0, :, 0, 1:].mean(0)
            if weights.numel() != 64:
                raise ValueError('Expected 8x8 patch grid')
            heat = weights.reshape(8, 8).repeat_interleave(4, 0).repeat_interleave(4, 1).cpu().numpy()
            axis.imshow(original)
            axis.imshow(heat, cmap='magma', alpha=0.48, interpolation='nearest')
            axis.set_title(f'id={index} true={label} pred={vr["predictions"][position]}')
            axis.axis('off')
        save_figure(fig, output / f'{name}_attention_fixed.png')

        provenance = dict(
            vit=vrow,
            resnet=rrow,
            selected_indices=[indices[p] for p in selected],
            layer='last',
            heads='mean',
            query='CLS',
            key='patches',
            grid=[8, 8],
        )
        (output / f'{name}_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')


def export_baseline_endpoints(
    registry_path: Path = OUTPUT / 'checkpoint_registry.csv',
    output: Path = Path('results/extension/paired'),
) -> None:
    """Đánh giá lại các checkpoint baseline CIFAR-10 ở hai mức 10% và 100% để xuất JSON ghép cặp."""
    output.mkdir(parents=True, exist_ok=True)
    rows = load_runs(registry_path)
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache = Path(tmp_dir)
        for ratio in ('0.10', '1.00'):
            for seed in (42, 43, 44):
                predictions = {}
                hashes = {}
                for row in rows:
                    if (row['scope'], row['ratio'], row['train_seed']) != ('main', ratio, str(seed)):
                        continue
                    ckpt = Path(row['checkpoint_path'])
                    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
                    if digest != row['checkpoint_sha256']:
                        raise ValueError(f'Invalid checkpoint: {ckpt}')
                    config = yaml.safe_load(Path(row['config_path']).read_text(encoding='utf-8'))
                    result = evaluate_checkpoint(ckpt, config, split='val', device='cpu')
                    result['checkpoint_sha256'] = digest
                    (cache / (row['run_id'] + '.json')).write_text(json.dumps(result), encoding='utf-8')
                    predictions[row['architecture']] = result
                    hashes[row['architecture']] = digest
                report = compare(predictions['vit'], predictions['resnet'])
                report.update(first='vit', second='resnet', checkpoint_sha256=hashes, device='cpu')
                (output / f'cifar10_{ratio}_seed{seed}.json').write_text(
                    json.dumps(report, indent=2), encoding='utf-8'
                )


def compute_baseline50_class_errors(
    paired_dir: Path = PAIRED_DIR,
    out_path: Path = Path('results/extension/cifar10_baseline50_class_errors.csv'),
) -> Path:
    """Tính chênh lệch lỗi ghép cặp theo từng lớp trên CIFAR-10 mức 50% qua 3 seed."""
    targets = CIFAR10('data', train=True).targets
    output = []
    for seed in (42, 43, 44):
        rows = load_runs(paired_dir / f'd50_s{seed}_errors.csv')
        ids = load_manifest(seed + 1984)['val_indices']
        if [int(r['index']) for r in rows] != ids or any(int(r['label']) != targets[i] for r, i in zip(rows, ids)):
            raise ValueError('Prediction export does not match validation manifest and labels')
        for cls, name in enumerate(CLASSES):
            subset = [r for r in rows if int(r['label']) == cls]
            vit = sum(int(r['vit']) == cls for r in subset)
            res = sum(int(r['resnet']) == cls for r in subset)
            both = sum(int(r['vit']) == int(r['resnet']) == cls for r in subset)
            output.append(dict(
                train_seed=seed,
                split_seed=seed + 1984,
                class_name=name,
                total=len(subset),
                both_correct=both,
                vit_only=vit - both,
                resnet_only=res - both,
                both_wrong=len(subset) - vit - res + both,
                resnet_minus_vit_pp=100 * (res - vit) / len(subset),
            ))
    write_csv(out_path, output, list(output[0]))
    return out_path


def summarize_cifar10_baselines(root: Path = Path('results/extension')) -> None:
    """Tổng hợp chênh lệch theo lớp và mức giảm khi dịch ảnh của ViT baseline trên CIFAR-10."""
    classes = load_runs(root / 'cifar10_baseline50_class_errors.csv')
    reports = {}
    for path in (root / 'robustness').glob('*.json'):
        report = json.loads(path.read_text(encoding='utf-8'))
        if report['dataset'] != 'cifar10' or report['model'] != 'src.models.vit:build_model':
            continue
        key = round(float(report['ratio']) * 100), report['train_seed']
        if key in reports or key[0] not in (10, 100) or key[1] not in (42, 43, 44):
            raise ValueError(f'Unexpected baseline: {path}')
        reports[key] = report

    def _stats(values):
        return dict(mean_pp=statistics.mean(values), sd_pp=statistics.stdev(values), per_seed_pp=values)

    gaps = {}
    for name in sorted({r['class_name'] for r in classes}):
        group = sorted((r for r in classes if r['class_name'] == name), key=lambda r: int(r['train_seed']))
        if [int(r['train_seed']) for r in group] != [42, 43, 44]:
            raise ValueError(f'Incomplete class: {name}')
        gaps[name] = _stats([float(r['resnet_minus_vit_pp']) for r in group])

    shifts = {
        str(r): {
            str(p): _stats([reports[r, s]['shifts'][str(p)]['drop_pp'] for s in (42, 43, 44)])
            for p in (1, 2, 4)
        }
        for r in (10, 100)
    }

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    names = sorted(gaps, key=lambda c: gaps[c]['mean_pp'])
    left.barh(names, [gaps[c]['mean_pp'] for c in names], xerr=[gaps[c]['sd_pp'] for c in names])
    left.set(xlabel='ResNet minus ViT accuracy (pp)', title='CIFAR-10 validation | 50% train')

    for ratio, group in shifts.items():
        right.errorbar(
            [1, 2, 4],
            [v['mean_pp'] for v in group.values()],
            yerr=[v['sd_pp'] for v in group.values()],
            marker='o',
            label=f'{ratio}% train',
        )
    right.axhline(0, color='grey', linewidth=0.7)
    right.set(
        xlabel='Translation (pixels)',
        ylabel='Clean minus translated accuracy (pp)',
        xticks=[1, 2, 4],
        title='ViT | four directions, reflect padding',
    )
    right.legend()
    fig.savefig(root / 'cifar10_baseline_analysis.png', dpi=150)
    plt.close(fig)

    (root / 'baseline_summary.json').write_text(
        json.dumps(
            dict(
                train_seeds=[42, 43, 44],
                split='val',
                resnet_minus_vit_50=gaps,
                vit_translation_drop=shifts,
            ),
            indent=2,
        ),
        encoding='utf-8',
    )


def _prediction_path(row: dict) -> Path:
    """Xác định tệp JSON chứa dự đoán từng ảnh đã lưu của một lượt chạy."""
    local = Path(row['predictions_path'])
    if local.is_file():
        return local
    return Path('results/extension/predictions') / (row['run_id'] + '.json')


def _load_or_eval_predictions(row: dict, use_original: bool) -> dict:
    """Đọc dự đoán đã xác thực SHA-256 hoặc chạy lại suy luận trên CPU khi cần đồng nhất thiết bị."""
    checkpoint = Path(row['checkpoint_path'])
    if sha256_file(checkpoint) != row['checkpoint_sha256']:
        raise ValueError(f'Checkpoint differs for {row["run_id"]}')
    if use_original:
        path = _prediction_path(row)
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


def _translation_contrasts(vit: dict, conv: dict):
    """Đọc cache hoặc đo mới độ sụt giảm accuracy khi dịch 1, 2, 4 pixel cho cặp ViT và ViT-Conv."""
    measurements = []
    for row in (vit, conv):
        directory = Path('results/extension/robustness')
        directory.mkdir(exist_ok=True, parents=True)
        path = directory / (row['run_id'] + '.json')
        value = (
            json.loads(path.read_text(encoding='utf-8'))
            if path.is_file()
            else measure(Path(row['checkpoint_path']), 'cpu')
        )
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
        yield dict(
            dataset=vit['dataset'], train_seed=vit['train_seed'], ratio=vit['ratio'],
            pixels=pixels, total=first['total'], vit_clean_correct=first['clean_correct'],
            conv_clean_correct=second['clean_correct'], vit_drop_pp=round(a['drop_pp'], 4),
            conv_drop_pp=round(b['drop_pp'], 4),
            conv_minus_vit_drop_pp=round(b['drop_pp'] - a['drop_pp'], 4),
            vit_consistency=a['consistency'], conv_consistency=b['consistency'],
            vit_retention=a['retention'], conv_retention=b['retention'],
        )


def export_seed_validation(
    seed: int,
    out: Path = Path('results/extension/seed_validation'),
    translations: bool = False,
) -> None:
    """Xuất các báo cáo JSON ghép cặp và bảng hiệu ứng validation cho một train_seed."""
    out.mkdir(exist_ok=True, parents=True)
    sources = load_runs(REGISTRY_DIR / 'extension_registry.csv')
    rows = {
        (r['dataset'], r['ratio'], r['architecture']): r
        for r in sources
        if r['train_seed'] == str(seed) and r['split'] == 'val'
    }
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
                shifts.extend(_translation_contrasts(vit, conv))

            pair = (vit, conv)
            original = (
                all(r['predictions_path'] and _prediction_path(r).is_file() for r in pair)
                and vit['gpu'] == conv['gpu']
                and vit['torch'] == conv['torch']
            )
            a, b = (_load_or_eval_predictions(r, original) for r in pair)
            if a['eval_device'] != b['eval_device']:
                raise ValueError('Endpoint predictions used different evaluation devices')

            report = compare(a, b, hierarchy if dataset == 'cifar100' else None)
            counts = report['all_images']
            for label, per_class in report['per_class'].items():
                if per_class['total'] != 5000 // len(a['class_names']):
                    raise ValueError(f'Unexpected validation denominator for {label}')
            for side, only, pred, row in zip(
                ('first', 'second'), ('first_only', 'second_only'), (a, b), pair, strict=True
            ):
                correct = counts['both_correct'] + counts[only]
                if correct != pred['correct'] or (original and correct != int(row['correct'])):
                    raise ValueError(f'Paired accuracy mismatch for {row["run_id"]}')
                if dataset == 'cifar100':
                    strat = report[side]
                    if strat['intra_errors'] + strat['inter_errors'] != counts['total'] - correct:
                        raise ValueError('Hierarchy totals do not match fine errors')

            report['models'] = {
                side: dict(
                    run_id=r['run_id'],
                    checkpoint_sha256=r['checkpoint_sha256'],
                    registry_correct=int(r['correct']),
                )
                for side, r in zip(('first', 'second'), pair, strict=True)
            }
            report['eval_device'] = a['eval_device']
            path = out / f'{dataset}_{ratio}_seed{seed}_paired.json'
            path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

        effects.append(dict(
            dataset=dataset, split='val', train_seed=seed, split_seed=vit['split_seed'],
            manifest_sha256=vit['manifest_sha256'], delta_10_pp=delta['0.10'],
            delta_50_pp=delta['0.50'], delta_100_pp=delta['1.00'],
            interaction_pp=round(delta['0.10'] - delta['1.00'], 2),
        ))

    write_csv(out / f'seed{seed}_effects.csv', effects, list(effects[0]))
    if translations:
        write_csv(out / f'seed{seed}_translations.csv', shifts, list(shifts[0]))


def check_correct(report: dict, side: str, row: dict, clean_counts: list[int]) -> None:
    """Xác thực số lượng ảnh đúng trong báo cáo ghép cặp khớp với registry và phép đo chưa dịch ảnh."""
    model = report['models'][side]
    if (model['registry_correct'] != int(row['correct'])
            or model['run_id'] != row['run_id']
            or model['checkpoint_sha256'] != row['checkpoint_sha256']):
        raise ValueError(f'Stale registry reference for {row["run_id"]}')
    counts = report['all_images']
    correct = counts[side + '_only'] + counts['both_correct']
    if report['eval_device'] == 'cpu':
        if any(correct != value for value in clean_counts):
            raise ValueError(f'CPU validation count differs for {row["run_id"]}')
    elif report['eval_device'] != 'cuda' or correct != int(row['correct']):
        raise ValueError(f'Unexpected device or GPU count for {row["run_id"]}')


def summarize_seed_validation(ext_root: Path = Path('results/extension')) -> None:
    """Hợp nhất kết quả đối chiếu validation của cả 3 seed cho RQ1, phân cấp RQ2 và dịch ảnh RQ3."""
    out_dir = ext_root / 'seed_validation'

    def _read_utf8_sig(path: Path) -> list[dict]:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def _seed_summary(values: dict[int, float]) -> dict:
        if set(values) != {seed for _, seed in SEEDS}:
            raise ValueError('Expected the three paired seeds')
        return {
            **{f'seed_{s}': values[s] for s in sorted(values)},
            'mean': round(statistics.mean(values.values()), 6),
            'sample_sd': round(statistics.stdev(values.values()), 6),
        }

    source = _read_utf8_sig(ext_root / 'registry/rq1_val_input.csv')
    registry = _read_utf8_sig(ext_root / 'registry/extension_registry.csv')
    if len(source) != 54 or len(registry) != 54 or any(r['split'] != 'val' for r in source):
        raise ValueError('Expected 54 validation runs')
    by_run = {(r['dataset'], r['ratio'], int(r['train_seed']), r['architecture']): r for r in registry}
    for row in source:
        key = row['dataset'], row['ratio'], int(row['train_seed']), row['architecture']
        if key not in by_run or any(by_run[key][k] != v for k, v in row.items()):
            raise ValueError(f'RQ1 input differs from registry for {key}')
    effects = paired_effects(source)

    shifts: dict[tuple[str, str, int], dict[int, dict]] = defaultdict(dict)
    expected = {(d, r, p) for d in ('cifar10', 'cifar100') for r in ('0.10', '1.00') for p in (1, 2, 4)}
    for _, seed in sorted(SEEDS):
        for row in _read_utf8_sig(out_dir / f'seed{seed}_translations.csv'):
            key = row['dataset'], row['ratio'], int(row['pixels'])
            if int(row['train_seed']) != seed or int(row['total']) != 5000 or seed in shifts[key]:
                raise ValueError(f'Invalid translation row for {key}, seed {seed}')
            shifts[key][seed] = row
    if shifts.keys() != expected or any(len(group) != len(SEEDS) for group in shifts.values()):
        raise ValueError('Incomplete translation protocol')

    paired, hierarchy, classes = [], [], defaultdict(dict)
    for split, seed in sorted(SEEDS):
        for dataset in ('cifar10', 'cifar100'):
            for ratio in ('0.10', '1.00'):
                path = out_dir / f'{dataset}_{ratio}_seed{seed}_paired.json'
                report = json.loads(path.read_text(encoding='utf-8'))
                protocol = report['protocol']
                counts = report['all_images']
                vit, conv = (by_run[dataset, ratio, seed, model] for model in ('vit', 'vit_conv'))
                if (protocol != dict(
                        dataset=dataset, ratio=ratio, train_seed=seed, split_seed=split,
                        split='val', manifest_sha256=vit['manifest_sha256'])
                        or counts['total'] != 5000
                        or any(sum(item[k] for item in report['per_class'].values()) != count
                               for k, count in counts.items())):
                    raise ValueError(f'Invalid protocol or per-class counts in {path}')

                for side, arch, row in [('first', 'vit', vit), ('second', 'conv', conv)]:
                    clean = [int(shifts[dataset, ratio, p][seed][arch + '_clean_correct']) for p in (1, 2, 4)]
                    check_correct(report, side, row, clean)

                group = dict(dataset=dataset, ratio=ratio, train_seed=seed)
                paired.append(dict(
                    **group,
                    device=report['eval_device'],
                    total=counts['total'],
                    both_correct=counts['both_correct'],
                    vit_only=counts['first_only'],
                    conv_only=counts['second_only'],
                    both_wrong=counts['both_wrong'],
                    paired_delta_pp=(counts['second_only'] - counts['first_only']) / 50,
                    registry_delta_pp=(int(conv['correct']) - int(vit['correct'])) / 50,
                ))
                for label, item in report['per_class'].items():
                    classes[dataset, ratio, label, item['total']][seed] = item['second_only'] - item['first_only']

                if dataset == 'cifar100':
                    for side, arch in [('first', 'vit'), ('second', 'vit_conv')]:
                        metrics = report[side]
                        errors = counts['total'] - counts['both_correct'] - counts[side + '_only']
                        if metrics['intra_errors'] + metrics['inter_errors'] != errors:
                            raise ValueError(f'Inconsistent hierarchy in {path}')
                        hierarchy.append(dict(**group, architecture=arch, total=5000, **metrics))

    per_class = [
        dict(dataset=d, ratio=r, label=label, images_per_seed=n, **_seed_summary(values))
        for (d, r, label, n), values in sorted(classes.items())
    ]
    robustness = []
    for (dataset, ratio, pixels), rows in sorted(shifts.items()):
        for field in (
            'vit_drop_pp', 'conv_drop_pp', 'conv_minus_vit_drop_pp',
            'vit_consistency', 'conv_consistency', 'vit_retention', 'conv_retention',
        ):
            values = {seed: float(row[field]) for seed, row in rows.items()}
            robustness.append(dict(dataset=dataset, ratio=ratio, pixels=pixels, metric=field, **_seed_summary(values)))

    write_csv(out_dir / 'rq1_effects.csv', effects, list(effects[0]))
    write_csv(out_dir / 'paired_counts.csv', paired, list(paired[0]))
    write_csv(out_dir / 'hierarchy.csv', hierarchy, list(hierarchy[0]))
    write_csv(out_dir / 'class_net_correct.csv', per_class, list(per_class[0]))
    write_csv(out_dir / 'translation_summary.csv', robustness, list(robustness[0]))


def main() -> None:
    """Chạy các tác vụ phân tích ghép cặp, ánh xạ phân cấp CIFAR-100 và tổng hợp validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p_hier = sub.add_parser('hierarchy')
    p_hier.add_argument('--root', type=Path, default=Path('data'))
    p_hier.add_argument('--out', type=Path, default=Path('results/splits/cifar100/hierarchy.json'))

    p_cmp = sub.add_parser('compare')
    p_cmp.add_argument('first', type=Path)
    p_cmp.add_argument('second', type=Path)
    p_cmp.add_argument('--hierarchy', type=Path)
    p_cmp.add_argument('--out', type=Path, required=True)

    p_rq1 = sub.add_parser('rq1')
    p_rq1.add_argument('input', type=Path)
    p_rq1.add_argument('output', type=Path)

    p_bp = sub.add_parser('baseline-pairs')
    p_bp.add_argument('--out', type=Path, default=PAIRED_DIR)
    p_bp.add_argument('--run', type=Path, action='append', required=True)

    sub.add_parser('baseline-endpoints')
    sub.add_parser('class-errors')
    sub.add_parser('baseline-summary')

    p_es = sub.add_parser('export-seed')
    p_es.add_argument('--seed', type=int, required=True, choices=(42, 43, 44))
    p_es.add_argument('--out', type=Path, default=Path('results/extension/seed_validation'))
    p_es.add_argument('--translations', action='store_true')

    sub.add_parser('summarize-seeds')
    args = parser.parse_args()

    if args.command == 'hierarchy':
        hierarchy = derive_mapping(args.root)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(hierarchy, indent=2) + '\n', encoding='utf-8')
    elif args.command == 'compare':
        read = lambda p: json.loads(p.read_text(encoding='utf-8'))
        report = compare(read(args.first), read(args.second), read(args.hierarchy) if args.hierarchy else None)
        report['files_sha256'] = {
            key: hashlib.sha256(path.read_bytes()).hexdigest()
            for key, path in [('first', args.first), ('second', args.second)]
        }
        with args.out.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
    elif args.command == 'rq1':
        with args.input.open(encoding='utf-8-sig', newline='') as stream:
            results = paired_effects(csv.DictReader(stream))
        with args.output.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
    elif args.command == 'baseline-pairs':
        torch.set_num_threads(4)
        export_pairs(args.run, args.out)
    elif args.command == 'baseline-endpoints':
        export_baseline_endpoints()
    elif args.command == 'class-errors':
        compute_baseline50_class_errors()
    elif args.command == 'baseline-summary':
        summarize_cifar10_baselines()
    elif args.command == 'export-seed':
        export_seed_validation(args.seed, args.out, args.translations)
    elif args.command == 'summarize-seeds':
        summarize_seed_validation()


if __name__ == '__main__':
    main()
