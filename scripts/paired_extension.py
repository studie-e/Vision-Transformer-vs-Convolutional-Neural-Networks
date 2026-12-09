"""Compare two src.evaluate prediction exports on identical images."""
import argparse
import json
from pathlib import Path

import numpy as np


def checked_arrays(result):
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


def hierarchy_metrics(truth, pred, probs, mapping):
    wrong = pred != truth
    same = mapping[pred] == mapping[truth]
    coarse_probs = np.stack([probs[:, mapping == c].sum(axis=1) for c in range(20)], axis=1)
    top5 = np.argsort(-probs, axis=1, kind='stable')[:, :5]
    return dict(fine_accuracy=float((~wrong).mean()), top5=float((top5 == truth[:, None]).any(axis=1).mean()),
                intra_errors=int((wrong & same).sum()), inter_errors=int((~same).sum()),
                coarse_from_fine=float(same.mean()),
                coarse_from_probs=float((coarse_probs.argmax(1) == mapping[truth]).mean()))


def compare(first, second, hierarchy=None):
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
        return dict(total=int(mask.sum()), both_correct=int((left & right).sum()),
                    first_only=int((left & ~right).sum()), second_only=int((~left & right).sum()),
                    both_wrong=int((~left & ~right).sum()))
    report = dict(protocol={k: first[k] for k in keys if k != 'class_names'},
                  all_images=counts(np.ones(len(ids), dtype=bool)),
                  per_class={name: counts(truth == i) for i, name in enumerate(first['class_names'])})
    if hierarchy is not None:
        mapping = np.asarray(hierarchy['fine_to_coarse'])
        if (first['dataset'] != 'cifar100' or first['class_names'] != hierarchy['classes']
                or mapping.shape != (100,) or not np.issubdtype(mapping.dtype, np.integer)
                or mapping.min() != 0 or mapping.max() != 19 or not np.all(np.bincount(mapping) == 5)):
            raise ValueError('Invalid hierarchy for these prediction files')
        for key, pred, probs in [('first', a, pa), ('second', b, pb)]:
            report[key] = hierarchy_metrics(truth, pred, probs, mapping)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--hierarchy', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    report = compare(read(args.first), read(args.second), read(args.hierarchy) if args.hierarchy else None)
    import hashlib
    report['files_sha256'] = {key: hashlib.sha256(path.read_bytes()).hexdigest()
                              for key, path in [('first', args.first), ('second', args.second)]}
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
