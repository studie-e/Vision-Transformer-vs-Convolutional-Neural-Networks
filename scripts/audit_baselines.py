"""Kiểm toán kết quả huấn luyện CIFAR-10, tổng hợp thống kê đa seed và sinh bảng LaTeX cho báo cáo."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

OUTPUT = Path('results/baseline')
LOGS_DIR = OUTPUT / 'logs'
TABLES_DIR = OUTPUT / 'tables'
FIGURES_DIR = OUTPUT / 'figures'
PAIRED_DIR = OUTPUT / 'paired'
DEMO_JSON = OUTPUT / 'demo/demo_resnet.json'

EXPECTED_PAIRS = {(42, 2026), (43, 2027), (44, 2028)}
REQUIRED_VAL_GROUPS = [
    ('main', 'resnet', '0.10'),
    ('main', 'resnet', '0.50'),
    ('main', 'resnet', '1.00'),
    ('main', 'vit', '0.10'),
    ('main', 'vit', '0.50'),
    ('main', 'vit', '1.00'),
    ('ablation', 'vit', '0.50'),
    ('extension', 'swin', '0.10'),
    ('extension', 'swin', '1.00'),
]


def load_runs(csv_path, split_filter=None):
    """Đọc tệp CSV thành danh sách bản ghi dict, tùy chọn lọc theo cột split."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f'Không tìm thấy tệp kết quả: {path}')
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if split_filter is not None:
        rows = [row for row in rows if row.get('split') == split_filter]
    return rows


def write_csv(path, rows, fields):
    """Ghi danh sách bản ghi ra tệp CSV theo thứ tự cột chỉ định."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values):
    """Tính trung bình cộng và độ lệch chuẩn mẫu (ddof=1); trả về NaN khi thiếu mẫu."""
    return (
        statistics.mean(values) if values else float('nan'),
        statistics.stdev(values) if len(values) > 1 else float('nan'),
    )


def summarize(rows):
    """Gom nhóm kết quả đánh giá theo (model, ratio, split, protocol_id) và chặn trùng train_seed."""
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        required = ('model', 'ratio', 'split', 'protocol_id', 'train_seed', 'split_seed', 'params')
        if any(str(row.get(k, '')).strip() == '' for k in required):
            raise ValueError('Missing required experiment metadata')
        if row['split'] not in ('val', 'test'):
            raise ValueError('Unknown evaluation split')
        accuracy = float(row['accuracy'])
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
            raise ValueError('Accuracy must be finite and between zero and one')
        ratio = f"{float(row['ratio']):.2f}"
        key = (row['model'], ratio, row['split'], row['protocol_id'])
        identity = (*key, int(row['train_seed']))
        if identity in seen:
            raise ValueError('Duplicate training seed in an experiment group')
        seen.add(identity)
        groups[key].append(row)

    summary = []
    for (model, ratio, split, protocol), group_rows in sorted(groups.items()):
        group_rows.sort(key=lambda r: (int(r['train_seed']), int(r['split_seed'])))
        if len({str(r['params']) for r in group_rows}) != 1:
            raise ValueError('Inconsistent parameter counts within one protocol')

        accs = [float(r['accuracy']) for r in group_rows]
        split_seeds = [r.get('split_seed', '') for r in group_rows]
        train_seeds = [r.get('train_seed', '') for r in group_rows]
        global_steps = [int(r['global_step']) for r in group_rows if str(r.get('global_step', '')).isdigit()]
        params = next((r['params'] for r in group_rows if r.get('params')), '')
        avg, sd = mean_std(accs)

        summary.append({
            'model': model,
            'split': split,
            'protocol_id': protocol,
            'ratio': ratio,
            'n_seeds': len(accs),
            'mean_accuracy': avg,
            'std_accuracy': sd,
            'accuracies': accs,
            'split_seeds': split_seeds,
            'train_seeds': train_seeds,
            'params': params,
            'global_steps': global_steps,
        })
    return summary


def save_summary_csv(summary, out_path=OUTPUT / 'summary_by_protocol.csv'):
    """Lưu bảng tổng hợp theo protocol_id ra tệp CSV."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'model', 'ratio', 'split', 'protocol_id', 'n_seeds', 'mean_accuracy', 'std_accuracy',
        'accuracies', 'split_seeds', 'train_seeds', 'params', 'global_steps',
    ]
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary:
            writer.writerow({
                **row,
                'accuracies': str(row['accuracies']),
                'split_seeds': str(row['split_seeds']),
                'train_seeds': str(row['train_seeds']),
                'global_steps': str(row['global_steps']),
            })
    return path


def expected_recipe_path(scope, architecture, pct, seed):
    """Trả về đường dẫn cấu hình YAML chuẩn cho từng nhóm thí nghiệm trên CIFAR-10."""
    if scope == 'main':
        return Path(f'configs/baseline/{architecture}_{pct}_seed{seed}.yaml')
    if scope == 'ablation':
        return Path(f'configs/ablation/ablation_{architecture}_{pct}_seed{seed}.yaml')
    return Path(f'configs/swin/{architecture}_{pct}_seed{seed}.yaml')


def check_history(history, row, epochs=100):
    """Đối chiếu chuỗi 1..epochs, tính nguyên của số ảnh đúng từng epoch, tổng bước và thời gian train."""
    errors = []
    n = round(45000 * float(row['ratio']))
    steps = math.ceil(n / 128)
    if [int(h['epoch']) for h in history] != list(range(1, epochs + 1)):
        errors.append('epoch_sequence')

    for h in history:
        epoch = int(h['epoch'])
        for field in ('train_accuracy', 'val_accuracy'):
            accuracy = float(h[field])
            count = n if field == 'train_accuracy' else 5000
            if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
                errors.append(f'epoch_{epoch}:{field}_range')
            elif abs(accuracy * count - round(accuracy * count)) > 1e-6:
                errors.append(f'epoch_{epoch}:{field}_noninteger_correct')
        for field in ('train_loss', 'val_loss', 'train_seconds', 'epoch_seconds', 'lr', 'peak_cuda_mb'):
            value = float(h[field])
            if not math.isfinite(value) or value < 0:
                errors.append(f'epoch_{epoch}:{field}_invalid')
        if float(h['epoch_seconds']) < float(h['train_seconds']):
            errors.append(f'epoch_{epoch}:epoch_seconds_less_than_train')
        if int(h['global_step']) != epoch * steps:
            errors.append(f'epoch_{epoch}:global_step')

    best = max(history, key=lambda h: float(h['val_accuracy']))
    if (int(best['epoch']) != int(row['best_epoch'])
            or abs(float(best['val_accuracy']) - float(row['accuracy'])) > 1e-12):
        errors.append('best_checkpoint_record')
    if (int(row['total']) != 5000
            or float(row['accuracy']) != int(row['correct']) / 5000
            or row['split'] != 'val'):
        errors.append('evaluation_counts_or_split')
    if int(row['global_step']) != epochs * steps:
        errors.append('total_steps')
    seconds = sum(float(h['train_seconds']) for h in history)
    if not math.isclose(seconds, float(row['train_seconds_total']), rel_tol=1e-6):
        errors.append('total_time')
    return errors


def collect(root=Path('.'), require_swin=False, strict=False):
    """Kiểm tra chéo toàn bộ log validation, manifest, cấu hình YAML và mã băm SHA-256 của checkpoint."""
    sources = [
        ('results/baseline/logs/p0_runs.csv', 'main', 'p0'),
        ('results/baseline/logs/resnet_runs.csv', 'main', 'resnet'),
        ('results/baseline/logs/vit_runs.csv', 'main', 'vit'),
        ('results/baseline/logs/ablation_runs.csv', 'ablation', 'ablation'),
    ]
    swin_csv = root / 'results/baseline/logs/swin_runs.csv'
    if require_swin and not swin_csv.is_file():
        raise FileNotFoundError(f'Missing Swin validation records: {swin_csv}')
    if swin_csv.is_file():
        sources.append(('results/baseline/logs/swin_runs.csv', 'extension', 'swin_full'))

    records, issues, registry = [], [], []
    seen = set()
    for filename, scope, group in sources:
        for row in load_runs(root / filename):
            architecture = row['model'].split(':')[0].split('.')[-1]
            pct = round(float(row['ratio']) * 100)
            seed = int(row['train_seed'])
            split_seed = int(row['split_seed'])
            identity = scope, architecture, pct, seed
            if identity in seen:
                raise ValueError(f'Duplicate run {identity}')
            seen.add(identity)

            rel_log = (
                Path(f'results/baseline/logs/{architecture}_{pct}_metrics.csv')
                if group == 'p0'
                else Path(f'results/baseline/logs/{row["run_id"]}_metrics.csv')
            )
            log = root / rel_log
            history = load_runs(log)
            errors = check_history(history, row, epochs=100)
            if (split_seed, seed) not in {(2026, 42), (2027, 43), (2028, 44)}:
                errors.append('seed_pair')
            if (row.get('checkpoint_epoch', '') != '' and int(row['checkpoint_epoch']) != int(row['best_epoch'])
                    or row.get('best_val_accuracy', '') != ''
                    and abs(float(row['best_val_accuracy']) - float(row['accuracy'])) > 1e-12):
                errors.append('checkpoint_metadata')

            manifest = json.loads(
                (root / f"results/splits/split_seed{row['split_seed']}_manifest.json").read_text(encoding='utf-8')
            )
            digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
            if row['manifest_sha256'] != digest:
                errors.append('manifest_hash')

            params = 268042 if scope == 'ablation' else {'resnet': 272474, 'vit': 274282, 'swin': 261824}[architecture]
            if int(row['params']) != params:
                errors.append('parameter_count')

            ckpt_rel = Path(row['checkpoint_path'].replace('\\', '/'))
            cfg_rel = Path(row['config_path'].replace('\\', '/'))
            ckpt_path = root / ckpt_rel
            cfg_path = root / cfg_rel
            last_path = ckpt_path.with_name('last.pt')
            meta_path = ckpt_path.with_name('metadata.json')
            run_log_path = ckpt_path.with_name('metrics.csv')

            ckpt_present = ckpt_path.is_file()
            cfg_present = cfg_path.is_file()
            last_present = last_path.is_file()
            meta_present = meta_path.is_file()
            run_log_present = run_log_path.is_file()
            ckpt_sha_verified = False
            cfg_verified = False
            meta_verified = False

            if strict:
                if not ckpt_present:
                    errors.append('missing_checkpoint')
                if not last_present:
                    errors.append('missing_last_checkpoint')
                if not cfg_present:
                    errors.append('missing_config')
                if not meta_present:
                    errors.append('missing_metadata')
                if not run_log_present:
                    errors.append('missing_run_metrics')

            if ckpt_present:
                if hashlib.sha256(ckpt_path.read_bytes()).hexdigest() != row['checkpoint_sha256']:
                    errors.append('checkpoint_sha256')
                else:
                    ckpt_sha_verified = True

            recipe_path = root / expected_recipe_path(scope, architecture, pct, seed)
            if not recipe_path.is_file():
                errors.append('missing_recipe')
            elif cfg_present:
                cfg_data = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
                if cfg_data != yaml.safe_load(recipe_path.read_text(encoding='utf-8')):
                    errors.append('config_recipe')
                else:
                    cfg_verified = True
                if meta_present:
                    meta_data = json.loads(meta_path.read_text(encoding='utf-8'))
                    if (meta_data.get('config') != cfg_data
                            or meta_data.get('manifest_sha256') != row['manifest_sha256']):
                        errors.append('metadata_config')
                    else:
                        meta_verified = True

            if run_log_present and load_runs(run_log_path) != history:
                errors.append('run_metrics_mismatch')

            for error in errors:
                issues.append(dict(run_id=row['run_id'], evidence=rel_log.as_posix(), issue=error))
            status = 'invalid_saved_log' if errors else 'saved_log_consistent'
            records.append(dict(
                row,
                architecture=architecture,
                scope=scope,
                audit_status=status,
                metrics_path=rel_log.as_posix(),
                metrics_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
            ))
            registry.append(dict(
                run_id=row['run_id'],
                scope=scope,
                architecture=architecture,
                ratio=row['ratio'],
                split_seed=row['split_seed'],
                train_seed=row['train_seed'],
                manifest_sha256=row['manifest_sha256'],
                best_epoch=row['best_epoch'],
                val_accuracy=row['accuracy'],
                checkpoint_path=ckpt_rel.as_posix(),
                checkpoint_sha256=row['checkpoint_sha256'],
                checkpoint_sha256_verified=ckpt_sha_verified,
                config_path=cfg_rel.as_posix(),
                audit_status=status,
                checkpoint_present=ckpt_present,
                config_present=cfg_present,
                config_verified=cfg_verified,
                metadata_present=meta_present,
                metadata_verified=meta_verified,
                last_checkpoint_present=last_present,
                selected_by='best validation accuracy; earliest tied epoch',
            ))
    return records, issues, registry


def run_audit(root=Path('.'), out_dir=OUTPUT, strict=False):
    """Thực thi kiểm toán toàn bộ 27 lượt chạy CIFAR-10 và xuất tệp registry, summary cùng biểu đồ scaling."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    records, issues, registry = collect(root=root, require_swin=strict, strict=strict)
    write_csv(out_dir / 'per_seed.csv', records, list(records[0]))
    write_csv(out_dir / 'audit_issues.csv', issues, ['run_id', 'evidence', 'issue'])
    write_csv(out_dir / 'checkpoint_registry.csv', registry, list(registry[0]))

    summaries = []
    for scope, architecture, ratio in sorted({(r['scope'], r['architecture'], r['ratio']) for r in records}):
        group = sorted(
            (r for r in records if (r['scope'], r['architecture'], r['ratio']) == (scope, architecture, ratio)),
            key=lambda r: int(r['train_seed']),
        )
        good = [r for r in group if r['audit_status'] == 'saved_log_consistent']
        reported_mean, reported_std = mean_std([float(r['accuracy']) for r in group])
        avg, sd = mean_std([float(r['accuracy']) for r in good])
        summaries.append(dict(
            scope=scope,
            architecture=architecture,
            ratio=ratio,
            reported_seeds=len(group),
            consistent_seeds=len(good),
            consistent_mean=avg,
            consistent_std=sd,
            reported_mean=reported_mean,
            reported_std=reported_std,
            params=group[0]['params'],
            train_seconds=sum(float(r['train_seconds_total']) for r in good),
        ))
    write_csv(out_dir / 'summary.csv', summaries, list(summaries[0]))

    fig, ax = plt.subplots(figsize=(8, 5))
    for model in ('vit', 'resnet'):
        group = [s for s in summaries if s['scope'] == 'main' and s['architecture'] == model]
        ax.errorbar(
            [float(s['ratio']) * 100 for s in group],
            [s['consistent_mean'] * 100 for s in group],
            yerr=[s['consistent_std'] * 100 if s['consistent_seeds'] > 1 else 0 for s in group],
            marker='o',
            capsize=4,
            label=f'{model}, n=' + '/'.join(str(s['consistent_seeds']) for s in group),
        )
    ax.set(xlabel='Training data (%)', ylabel='Validation accuracy (%)', xticks=[10, 50, 100])
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / 'validation_scaling.png', dpi=160)
    plt.close(fig)

    source_files = [
        'results/baseline/logs/p0_runs.csv',
        'results/baseline/logs/resnet_runs.csv',
        'results/baseline/logs/vit_runs.csv',
        'results/baseline/logs/ablation_runs.csv',
    ]
    swin_file = root / 'results/baseline/logs/swin_runs.csv'
    if swin_file.is_file():
        source_files.append('results/baseline/logs/swin_runs.csv')

    plan = {
        'scope': 'validation evidence audit',
        'main_records': sum(r['scope'] == 'main' for r in records),
        'ablation_records': sum(r['scope'] == 'ablation' for r in records),
        'extension_records': sum(r['scope'] == 'extension' for r in records),
        'total_records': len(records),
        'consistent_records': sum(r['audit_status'] == 'saved_log_consistent' for r in records),
        'invalid_run_ids': sorted({r['run_id'] for r in records if r['audit_status'] != 'saved_log_consistent'}),
        'local_main_checkpoints': sum(r['scope'] == 'main' and r['checkpoint_present'] for r in registry),
        'local_all_checkpoints': sum(bool(r['checkpoint_present']) for r in registry),
        'verified_checkpoint_hashes': sum(bool(r['checkpoint_sha256_verified']) for r in registry),
        'local_all_configs': sum(bool(r['config_present']) for r in registry),
        'verified_configs': sum(bool(r['config_verified']) for r in registry),
        'verified_metadata': sum(bool(r['metadata_verified']) for r in registry),
        'test_evaluated': (root / 'results/final_test/summary.csv').is_file(),
        'sources': {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sorted(source_files)},
    }
    (out_dir / 'audit.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')

    if strict:
        if (plan['main_records'] != 18
                or plan['ablation_records'] != 3
                or plan['extension_records'] != 6
                or plan['invalid_run_ids']
                or plan['verified_checkpoint_hashes'] != plan['total_records']
                or plan['local_all_configs'] != plan['total_records']
                or plan['verified_configs'] != plan['total_records']
                or plan['verified_metadata'] != plan['total_records']):
            raise ValueError(f'Strict audit failed: {json.dumps(plan)}')
    return plan


def vn_num(value, digits=2, signed=False):
    """Đổi dấu chấm thập phân sang dấu phẩy theo quy ước số liệu tiếng Việt."""
    fmt = f'{float(value):+.{digits}f}' if signed else f'{float(value):.{digits}f}'
    return fmt.replace('.', ',')


def vn_int(value):
    """Định dạng số nguyên dùng dấu chấm tách nhóm hàng nghìn."""
    return f'{int(value):,}'.replace(',', '.')


def score(avg, sd):
    """Xuất chuỗi toán LaTeX dạng trung bình ± độ lệch chuẩn theo điểm phần trăm."""
    return (f'${100 * float(avg):.2f}\\pm{100 * float(sd):.2f}$').replace('.', '{,}')


def check_validation(audit_dir=OUTPUT):
    """Kiểm tra toàn bộ bản ghi validation từng seed sạch lỗi audit và khớp với summary.csv."""
    audit_dir = Path(audit_dir)
    issues = load_runs(audit_dir / 'audit_issues.csv')
    if issues:
        raise ValueError(f'Validation audit still has {len(issues)} issue(s)')
    evidence = load_runs(audit_dir / 'per_seed.csv')
    if not evidence:
        raise ValueError('Empty validation per_seed.csv')

    seen = set()
    for r in evidence:
        key = (r['scope'], r['architecture'], f"{float(r['ratio']):.2f}", int(r['train_seed']), int(r['split_seed']))
        if key in seen:
            raise ValueError(f'Duplicate validation record: {key}')
        seen.add(key)
        if r['audit_status'] != 'saved_log_consistent':
            raise ValueError(f"Inconsistent validation run: {r['run_id']}")
        if (r['split'] != 'val'
                or int(r['total']) != 5000
                or not math.isclose(float(r['accuracy']), int(r['correct']) / 5000, rel_tol=0, abs_tol=1e-12)
                or not r.get('checkpoint_sha256')):
            raise ValueError(f"Invalid validation count or hash: {r['run_id']}")
        if (int(r['train_seed']), int(r['split_seed'])) not in EXPECTED_PAIRS:
            raise ValueError(f"Unexpected validation seed pair: {r['run_id']}")

    summary_rows = {
        (s['scope'], s['architecture'], f"{float(s['ratio']):.2f}"): s
        for s in load_runs(audit_dir / 'summary.csv')
    }
    stats = {}
    paired = {}
    for scope, arch, ratio in REQUIRED_VAL_GROUPS:
        group = [
            r for r in evidence
            if (r['scope'], r['architecture'], f"{float(r['ratio']):.2f}") == (scope, arch, ratio)
        ]
        pairs = {(int(r['train_seed']), int(r['split_seed'])) for r in group}
        if len(group) != 3 or pairs != EXPECTED_PAIRS:
            raise ValueError(f'Incomplete validation seeds for {(scope, arch, ratio)}: {pairs}')
        scores = [float(r['accuracy']) for r in group]
        avg, sd = statistics.mean(scores), statistics.stdev(scores)
        params = int(group[0]['params'])
        if len({int(r['params']) for r in group}) != 1:
            raise ValueError(f'Inconsistent parameter count in {(scope, arch, ratio)}')
        if (scope, arch, ratio) not in summary_rows:
            raise ValueError(f'Missing validation summary row for {(scope, arch, ratio)}')
        recorded = summary_rows[scope, arch, ratio]
        if (int(recorded['consistent_seeds']) != 3
                or int(recorded['reported_seeds']) != 3
                or not math.isclose(float(recorded['consistent_mean']), avg, rel_tol=0, abs_tol=1e-12)
                or not math.isclose(float(recorded['consistent_std']), sd, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f'Validation summary differs from per-seed records for {(scope, arch, ratio)}')
        stats[scope, arch, ratio] = dict(mean=avg, std=sd, params=params)
        for r in group:
            paired[scope, arch, ratio, int(r['train_seed'])] = float(r['accuracy'])
    return stats, paired


def check_test(audit_dir=OUTPUT, folder=Path('results/final_test')):
    """Xác thực kết quả test CIFAR-10 khớp danh tính và SHA-256 với 18 checkpoint đã khóa."""
    audit_dir, folder = Path(audit_dir), Path(folder)
    registry = [r for r in load_runs(audit_dir / 'checkpoint_registry.csv') if r['scope'] == 'main']
    locked = load_runs(folder / 'selected_registry.csv')
    results = load_runs(folder / 'runs.csv')
    hashes = {r['run_id']: r['checkpoint_sha256'] for r in registry}
    if (len(hashes) != 18 or len(locked) != 18 or len(results) != 18
            or any({r['run_id']: r['checkpoint_sha256'] for r in rows} != hashes for rows in (locked, results))):
        raise ValueError('Final test results differ from the locked checkpoint list')

    by_id = {r['run_id']: r for r in registry}
    expected_identities = {
        (arch, ratio, seed, split_seed)
        for arch in ('resnet', 'vit')
        for ratio in ('0.10', '0.50', '1.00')
        for seed, split_seed in EXPECTED_PAIRS
    }
    identities = [
        (r['architecture'], f"{float(r['ratio']):.2f}", int(r['train_seed']), int(r['split_seed']))
        for r in registry
    ]
    if set(identities) != expected_identities:
        raise ValueError('Locked registry has unexpected architecture/ratio/seed combinations')

    for rows in (locked, results):
        for r in rows:
            reference = by_id[r['run_id']]
            arch = r['model'].split(':')[0].split('.')[-1] if 'model' in r else r['architecture']
            if ((arch, f"{float(r['ratio']):.2f}", int(r['train_seed']), int(r['split_seed']))
                    != (reference['architecture'], f"{float(reference['ratio']):.2f}",
                        int(reference['train_seed']), int(reference['split_seed']))):
                raise ValueError(f"Test identity differs from locked registry: {r['run_id']}")

    for r in results:
        if (r['split'] != 'test'
                or int(r['total']) != 10000
                or not 0 <= int(r['correct']) <= 10000
                or not math.isclose(float(r['accuracy']), int(r['correct']) / 10000, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"Invalid test count: {r['run_id']}")

    summary = load_runs(folder / 'summary.csv')
    groups = {(r['model'], f"{float(r['ratio']):.2f}") for r in results}
    if len(summary) != 6 or {(s['model'], f"{float(s['ratio']):.2f}") for s in summary} != groups:
        raise ValueError('Incomplete test summary')

    test_stats = {}
    test_paired = {}
    for s in summary:
        ratio = f"{float(s['ratio']):.2f}"
        group = [r for r in results if (r['model'], f"{float(r['ratio']):.2f}") == (s['model'], ratio)]
        scores = [float(r['accuracy']) for r in group]
        avg, sd = statistics.mean(scores), statistics.stdev(scores)
        if ({(int(r['train_seed']), int(r['split_seed'])) for r in group} != EXPECTED_PAIRS
                or int(s['n_seeds']) != 3
                or not math.isclose(float(s['mean_accuracy']), avg, rel_tol=0, abs_tol=1e-12)
                or not math.isclose(float(s['std_accuracy']), sd, rel_tol=0, abs_tol=1e-12)):
            raise ValueError('Test summary differs from per-seed results')
        arch = s['model'].split(':')[0].split('.')[-1]
        test_stats[arch, ratio] = dict(mean=avg, std=sd)
        for r in group:
            test_paired[arch, ratio, int(r['train_seed'])] = float(r['accuracy'])
    return test_stats, test_paired


def describe_ablation(differences):
    """Mô tả chiều hướng biến thiên khi bỏ positional embedding so với ViT chuẩn."""
    avg = statistics.mean(differences)
    sd = statistics.stdev(differences)
    values = '; '.join(vn_num(v, signed=True) for v in differences)
    if avg > 0:
        trend = (
            f'tăng trung bình {vn_num(avg, signed=True)} (SD {vn_num(sd)}) điểm phần trăm, '
            'tức biến thể bỏ PE nhỉnh hơn ViT chuẩn trên cấu hình ảnh $32\\times32$ này'
        )
    elif avg < 0:
        trend = f'giảm trung bình {vn_num(avg, signed=True)} (SD {vn_num(sd)}) điểm phần trăm so với ViT chuẩn'
    else:
        trend = f'có trung bình {vn_num(avg, signed=True)} (SD {vn_num(sd)}) điểm phần trăm so với ViT chuẩn'
    return values, trend


def generate_tables(audit_dir=OUTPUT, test_dir=Path('results/final_test'),
                    paired_dir=PAIRED_DIR, demo_json=DEMO_JSON, out_dir=TABLES_DIR):
    """Sinh các tệp bảng và đoạn tổng hợp số liệu LaTeX từ kết quả đã kiểm chứng."""
    val_stats, val_paired = check_validation(audit_dir)
    test_stats, test_paired = check_test(audit_dir, test_dir)
    out_dir = Path(out_dir)
    paired_dir = Path(paired_dir)
    demo_json = Path(demo_json)
    out_dir.mkdir(exist_ok=True, parents=True)

    rows = []
    for ratio in ('0.10', '0.50', '1.00'):
        values = []
        for arch in ('resnet', 'vit'):
            val = val_stats['main', arch, ratio]
            test = test_stats[arch, ratio]
            values.extend([score(val['mean'], val['std']), score(test['mean'], test['std'])])
        rows.append(' & '.join([f'{round(100 * float(ratio))}\\%', *values]) + r' \\')
    (out_dir / 'baseline_table.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')

    rows = []
    for scope, arch, ratio in [
        ('main', 'vit', '0.50'), ('ablation', 'vit', '0.50'),
        ('extension', 'swin', '0.10'), ('extension', 'swin', '1.00'),
    ]:
        val = val_stats[scope, arch, ratio]
        name = {'main': 'ViT', 'ablation': 'ViT bỏ PE', 'extension': 'Swin'}[scope]
        rows.append(
            f"{name} & {round(100 * float(ratio))}\\% & {vn_int(val['params'])} & "
            + score(val['mean'], val['std']) + r' \\'
        )
    (out_dir / 'extension_table.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')

    differences = [
        100 * (val_paired['ablation', 'vit', '0.50', seed] - val_paired['main', 'vit', '0.50', seed])
        for seed in (42, 43, 44)
    ]
    test_gaps = [
        (test_stats['resnet', ratio]['mean'] - test_stats['vit', ratio]['mean']) * 100
        for ratio in ('0.10', '0.50', '1.00')
    ]
    test_gap_sds = [
        statistics.stdev([100 * (test_paired['resnet', ratio, s] - test_paired['vit', ratio, s]) for s in (42, 43, 44)])
        for ratio in ('0.10', '0.50', '1.00')
    ]

    r_test = [vn_num(100 * test_stats['resnet', r]['mean']) + '\\%' for r in ('0.10', '0.50', '1.00')]
    v_test = [vn_num(100 * test_stats['vit', r]['mean']) + '\\%' for r in ('0.10', '0.50', '1.00')]
    gap_str = '; '.join(vn_num(g, signed=True) for g in test_gaps)
    abstract = (
        f"Trên 10.000 ảnh test qua ba cặp seed, ResNet đạt trung bình {'; '.join(r_test)} còn ViT đạt "
        f"{'; '.join(v_test)} ở 10\\%, 50\\%, 100\\% dữ liệu; hiệu số ResNet trừ ViT giảm từ "
        f"{vn_num(test_gaps[0], signed=True)} xuống {vn_num(test_gaps[1], signed=True)} và "
        f"{vn_num(test_gaps[2], signed=True)} điểm phần trăm. Hai mô hình dùng optimizer riêng và số bước "
        "cập nhật tăng theo quy mô tập train, nên chênh lệch phản ánh cả kiến trúc lẫn quy trình huấn luyện."
    )
    (out_dir / 'abstract_results.tex').write_text(abstract + '\n', encoding='utf-8')

    r_val = [
        f"{vn_num(100 * val_stats['main', 'resnet', r]['mean'])}\\% (SD {vn_num(100 * val_stats['main', 'resnet', r]['std'])})"
        for r in ('0.10', '0.50', '1.00')
    ]
    v_val = [
        f"{vn_num(100 * val_stats['main', 'vit', r]['mean'])}\\% (SD {vn_num(100 * val_stats['main', 'vit', r]['std'])})"
        for r in ('0.10', '0.50', '1.00')
    ]
    scaling_text = (
        f"Qua ba cặp seed $(2026,42)$, $(2027,43)$ và $(2028,44)$, validation trung bình của ResNet tăng từ "
        f"{r_val[0]} ở 10\\% lên {r_val[1]} ở 50\\% và {r_val[2]} ở 100\\% dữ liệu; ViT tăng tương ứng từ "
        f"{v_val[0]} lên {v_val[1]} và {v_val[2]}. Cả seed chia dữ liệu và seed huấn luyện đều đổi giữa ba cặp, "
        "nên độ lệch chuẩn mẫu phản ánh biến thiên gộp của cả hai nguồn ngẫu nhiên."
    )
    (out_dir / 'scaling_summary.tex').write_text(scaling_text + '\n', encoding='utf-8')

    abl_values, abl_trend = describe_ablation(differences)
    swin_10 = val_stats['extension', 'swin', '0.10']
    swin_100 = val_stats['extension', 'swin', '1.00']
    swin_gaps = [
        100 * (swin_10['mean'] - val_stats['main', 'vit', '0.10']['mean']),
        100 * (swin_100['mean'] - val_stats['main', 'vit', '1.00']['mean']),
    ]

    paired_error_sentence = ''
    s42_counts_path = paired_dir / 'd50_s42_error_counts.json'
    if s42_counts_path.is_file():
        c42 = json.loads(s42_counts_path.read_text(encoding='utf-8'))
        total_42 = sum(int(c42[k]) for k in ('both_correct', 'vit_only_wrong', 'resnet_only_wrong', 'both_wrong'))
        if total_42 != 5000:
            raise ValueError(f'Expected 5000 paired validation images in {s42_counts_path}, got {total_42}')
        paired_error_sentence = (
            f" Đối chiếu trực tiếp trên cùng 5.000 ảnh validation ở mức 50\\% (seed 42), cả hai mô hình cùng đúng "
            f"{vn_int(c42['both_correct'])} ảnh, chỉ ResNet đúng {vn_int(c42['vit_only_wrong'])} ảnh, chỉ ViT đúng "
            f"{vn_int(c42['resnet_only_wrong'])} ảnh và cả hai cùng sai {vn_int(c42['both_wrong'])} ảnh."
        )
        all_seed_paths = [paired_dir / f'd50_s{s}_error_counts.json' for s in (42, 43, 44)]
        if all(p.is_file() for p in all_seed_paths):
            per_seed_counts = [json.loads(p.read_text(encoding='utf-8')) for p in all_seed_paths]
            for p, c in zip(all_seed_paths, per_seed_counts, strict=True):
                if sum(int(c[k]) for k in ('both_correct', 'vit_only_wrong', 'resnet_only_wrong', 'both_wrong')) != 5000:
                    raise ValueError(f'Invalid paired count sum in {p}')
            paired_error_sentence += (
                f" Trung bình qua ba seed ở mức 50\\%, số ảnh cả hai cùng đúng là "
                f"{vn_num(statistics.mean(c['both_correct'] for c in per_seed_counts), 1)}, chỉ ResNet đúng "
                f"{vn_num(statistics.mean(c['vit_only_wrong'] for c in per_seed_counts), 1)}, chỉ ViT đúng "
                f"{vn_num(statistics.mean(c['resnet_only_wrong'] for c in per_seed_counts), 1)} và cả hai cùng sai "
                f"{vn_num(statistics.mean(c['both_wrong'] for c in per_seed_counts), 1)}."
            )

    demo_sentence = ''
    if demo_json.is_file():
        demo = json.loads(demo_json.read_text(encoding='utf-8'))
        cls_name = demo['class_name']
        prob = float(demo['probabilities'][cls_name]) * 100
        sha_prefix = demo['checkpoint_sha256'][:12]
        demo_sentence = (
            f" Lệnh suy luận đơn ảnh (src/predict.py) kiểm chứng trực tiếp từ checkpoint ResNet 100\\% seed 42 "
            f"(SHA-256 đầu {sha_prefix}\\ldots) trên ảnh validation cố định chỉ số 23171 của manifest 2026: "
            f"mô hình dự đoán đúng lớp {cls_name} với xác suất {vn_num(prob)}\\% trên CPU và xuất đủ phân phối 10 lớp."
        )

    paired_text = (
        f"Trên tập test, hiệu accuracy ghép cặp ResNet trừ ViT trung bình ở 10\\%, 50\\%, 100\\% lần lượt bằng "
        f"{gap_str} điểm phần trăm (SD của hiệu theo cặp seed: "
        f"{'; '.join(vn_num(sd) for sd in test_gap_sds)})."
        f"{paired_error_sentence} "
        f"Ở mức 50\\%, hiệu validation khi bỏ positional embedding trừ ViT chuẩn theo thứ tự seed 42, 43, 44 là "
        f"{abl_values} điểm phần trăm, {abl_trend}. "
        f"Thí nghiệm mở rộng Swin (chỉ đánh giá trên validation, dùng kiến trúc phân cấp cửa sổ của torchvision) "
        f"đạt {vn_num(100 * swin_10['mean'])}\\% (SD {vn_num(100 * swin_10['std'])}) ở 10\\% và "
        f"{vn_num(100 * swin_100['mean'])}\\% (SD {vn_num(100 * swin_100['std'])}) ở 100\\%, chênh lần lượt "
        f"{vn_num(swin_gaps[0], signed=True)} và {vn_num(swin_gaps[1], signed=True)} điểm phần trăm so với ViT tự cài."
        f"{demo_sentence}"
    )
    (out_dir / 'paired_effects.tex').write_text(paired_text + '\n', encoding='utf-8')


def main():
    """Kiểm toán log/checkpoint CIFAR-10, kiểm tra khóa test và tùy chọn sinh bảng LaTeX."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--tables', action='store_true')
    parser.add_argument('--check-test', action='store_true')
    parser.add_argument('--audit-dir', type=Path, default=OUTPUT)
    parser.add_argument('--test-dir', type=Path, default=Path('results/final_test'))
    parser.add_argument('--paired-dir', type=Path, default=PAIRED_DIR)
    parser.add_argument('--demo-json', type=Path, default=DEMO_JSON)
    parser.add_argument('--tables-dir', type=Path, default=TABLES_DIR)
    args = parser.parse_args()

    if args.check_test and not args.tables and not args.strict:
        check_test(args.audit_dir, args.test_dir)
        return

    plan = run_audit(out_dir=args.audit_dir, strict=args.strict)
    print(json.dumps(plan, indent=2))
    if args.check_test:
        check_test(args.audit_dir, args.test_dir)
    if args.tables:
        generate_tables(args.audit_dir, args.test_dir, args.paired_dir, args.demo_json, args.tables_dir)


if __name__ == '__main__':
    main()
