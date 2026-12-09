"""Collect validation predictions at the two endpoint ratios from locked CIFAR-10 baselines."""
import csv
import hashlib
import json
from pathlib import Path

import yaml

from scripts.paired_extension import compare
from src.evaluate import evaluate_checkpoint


def main():
    cache = Path('tmp/extension_baseline_predictions')
    cache.mkdir(parents=True, exist_ok=True)
    output = Path('results/extension/paired')
    output.mkdir(parents=True, exist_ok=True)
    with Path('results/hien_week4/checkpoint_registry.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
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
            (output / f'cifar10_{ratio}_seed{seed}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
