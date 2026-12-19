"""Đo định lượng 3 chỉ số patch-to-patch attention theo từng layer và head trên tập validation cho RQ2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.checkpoint import load_checkpoint
from src.data import (
    dataset_type,
    load_manifest,
    make_eval_transform,
    manifest_digest,
    splits_directory,
    validate_manifest,
)
from src.evaluate import checked_config


def _load_factory(path: str):
    """Tìm hàm khởi tạo mô hình từ biểu thức 'module:callable'."""
    module, name = path.split(':')
    return getattr(importlib.import_module(module), name)


def build_patch_geometry(grid_h: int = 8, grid_w: int = 8, chebyshev_radius: int = 1):
    """Tính ma trận khoảng cách Euclid từng cặp và mặt nạ lân cận Chebyshev trên lưới patch."""
    n = grid_h * grid_w
    coords = torch.tensor([(i // grid_w, i % grid_w) for i in range(n)], dtype=torch.float32)
    diff = coords[:, None, :] - coords[None, :, :]
    dist_grid = torch.sqrt((diff ** 2).sum(dim=-1))
    cheb = diff.abs().max(dim=-1).values
    local_mask = (cheb <= chebyshev_radius).to(torch.float32)
    return dist_grid, local_mask


def uniform_attention_baseline(
    grid_h: int = 8,
    grid_w: int = 8,
    patch_size: int = 4,
    chebyshev_radius: int = 1,
) -> dict[str, dict[str, float]]:
    """Tính giá trị đường nền giải tích khi phân bố attention giữa các patch đồng đều hoàn toàn."""
    n = grid_h * grid_w
    dist_grid, local_mask = build_patch_geometry(grid_h, grid_w, chebyshev_radius)
    dist_grid64 = dist_grid.to(torch.float64)
    local_mask64 = local_mask.to(torch.float64)
    eye = torch.eye(n, dtype=torch.float64)
    out = {}
    for diag_mode, include_diag in (('include_diag', True), ('exclude_diag', False)):
        if include_diag:
            weights = torch.full((n, n), 1.0 / n, dtype=torch.float64)
            k = n
        else:
            weights = (1.0 - eye) / (n - 1)
            k = n - 1
        mean_dist = float((weights * dist_grid64).sum(dim=-1).mean().item())
        entropy_nats = float(math.log(k))
        local_ratio = float((weights * local_mask64).sum(dim=-1).mean().item())
        out[diag_mode] = {
            'mean_distance_patches': mean_dist,
            'mean_distance_px': mean_dist * patch_size,
            'entropy_nats': entropy_nats,
            'entropy_norm': 1.0,
            'local_ratio': local_ratio,
            'self_attn_diag': (1.0 / n) if include_diag else 0.0,
            'cls_mass': 0.0,
        }
    return out


def compute_patch_attention_stats(
    attn: torch.Tensor,
    dist_grid: torch.Tensor,
    local_mask: torch.Tensor,
    include_diag: bool = True,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Tách ma trận patch-to-patch khỏi CLS, chuẩn hóa lại từng hàng và tính tổng các chỉ số trên một batch."""
    if attn.ndim != 4 or attn.shape[-2] != attn.shape[-1]:
        raise ValueError(f'Expected attention tensor [B, H, N, N], got {tuple(attn.shape)}')
    n_patches = dist_grid.shape[0]
    if attn.shape[-1] != n_patches + 1:
        raise ValueError(f'Expected {n_patches + 1} tokens (1 CLS + {n_patches} patches), got {attn.shape[-1]}')

    raw_p2p = attn[:, :, 1:, 1:].to(torch.float32)
    cls_mass = attn[:, :, 1:, 0].to(torch.float32).mean(dim=-1)

    eye = torch.eye(n_patches, dtype=torch.float32, device=raw_p2p.device)
    if include_diag:
        masked = raw_p2p
        k = n_patches
    else:
        masked = raw_p2p * (1.0 - eye)
        k = n_patches - 1

    denom = masked.sum(dim=-1, keepdim=True).clamp_min(eps)
    norm_w = masked / denom

    self_diag = (norm_w * eye).sum(dim=-1).mean(dim=-1) if include_diag else torch.zeros_like(cls_mass)
    dist = (norm_w * dist_grid.to(norm_w.device)).sum(dim=-1).mean(dim=-1)
    entropy = -(norm_w * norm_w.clamp_min(eps).log()).sum(dim=-1).mean(dim=-1)
    entropy_norm = entropy / math.log(k)
    local_ratio = (norm_w * local_mask.to(norm_w.device)).sum(dim=-1).mean(dim=-1)

    return {
        'distance_sum': dist.sum(dim=0),
        'entropy_nats_sum': entropy.sum(dim=0),
        'entropy_norm_sum': entropy_norm.sum(dim=0),
        'local_ratio_sum': local_ratio.sum(dim=0),
        'self_diag_sum': self_diag.sum(dim=0),
        'cls_mass_sum': cls_mass.sum(dim=0),
    }


def _build_val_loader(config: dict, batch_size: int = 256):
    """Dựng DataLoader 5.000 ảnh validation từ manifest đã xác thực."""
    data_cfg = config['data']
    dataset = data_cfg.get('dataset', 'cifar10')
    root = data_cfg.get('root', 'data')
    split_seed = int(data_cfg['split_seed'])
    splits_dir = data_cfg.get('splits_dir', splits_directory(dataset))
    manifest = load_manifest(split_seed, splits_dir)
    if manifest.get('dataset', 'cifar10') != dataset:
        raise ValueError(f'Dataset mismatch: config={dataset}, manifest={manifest.get("dataset")}')
    base = dataset_type(dataset)(
        root=root,
        train=True,
        transform=make_eval_transform(dataset),
        download=False,
    )
    validate_manifest(manifest, base.targets, split_seed)
    val_ds = Subset(base, manifest['val_indices'])
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return loader, manifest_digest(manifest)


def evaluate_run_attention(
    run_dir: Path,
    *,
    device: str = 'cpu',
    batch_size: int = 256,
    chebyshev_radius: int = 1,
    scope: str = 'rq2_main',
) -> tuple[list[dict], list[dict], dict]:
    """Chạy suy luận trên 5.000 ảnh validation cho một checkpoint ViT/ViT-Conv và gom chỉ số theo layer/head."""
    cfg_path = run_dir / 'config.yaml'
    ckpt_path = run_dir / 'best.pt'
    config = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    state = load_checkpoint(ckpt_path)
    checked_config(state, config)

    arch = config['model']['factory'].split(':')[0].split('.')[-1]
    if arch not in ('vit', 'vit_conv'):
        raise ValueError(f'Unsupported architecture for attention RQ2: {arch}')

    dataset = config['data'].get('dataset', 'cifar10')
    ratio = f"{float(config['data']['ratio']):.2f}"
    split_seed = int(config['data']['split_seed'])
    train_seed = int(config['seed'])
    patch_size = int(config['model']['kwargs'].get('patch_size', 4))
    image_size = int(config['model']['kwargs'].get('image_size', 32))
    grid_h = image_size // patch_size
    grid_w = image_size // patch_size
    depth = int(config['model']['kwargs'].get('depth', 4))
    num_heads = int(config['model']['kwargs'].get('num_heads', 4))
    use_pos_embed = bool(config['model']['kwargs'].get('use_pos_embed', True))

    model = _load_factory(config['model']['factory'])(config)
    model.load_state_dict(state['model'])
    model.to(device).eval()

    loader, m_digest = _build_val_loader(config, batch_size=batch_size)
    if state.get('manifest_sha256') != m_digest:
        raise ValueError(f'{run_dir}: manifest_sha256 mismatch')

    dist_grid, local_mask = build_patch_geometry(grid_h, grid_w, chebyshev_radius)
    dist_grid = dist_grid.to(device)
    local_mask = local_mask.to(device)

    accum = {
        (layer, diag_mode): {
            k: torch.zeros(num_heads, dtype=torch.float64, device=device)
            for k in (
                'distance_sum', 'entropy_nats_sum', 'entropy_norm_sum',
                'local_ratio_sum', 'self_diag_sum', 'cls_mass_sum',
            )
        }
        for layer in range(depth)
        for diag_mode in ('include_diag', 'exclude_diag')
    }
    total_images = 0

    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device)
            _ = model(images)
            attns = model.get_attention_weights()
            if len(attns) != depth:
                raise ValueError(f'{run_dir}: expected {depth} attention layers, got {len(attns)}')
            total_images += images.shape[0]
            for layer_idx, w in enumerate(attns):
                for diag_mode, include_diag in (('include_diag', True), ('exclude_diag', False)):
                    stats = compute_patch_attention_stats(w, dist_grid, local_mask, include_diag=include_diag)
                    bucket = accum[layer_idx, diag_mode]
                    for k, val in stats.items():
                        bucket[k] += val.to(torch.float64)

    if total_images != 5000:
        raise ValueError(f'{run_dir}: expected 5000 validation images, got {total_images}')

    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    layer_rows = []
    head_rows = []
    for diag_mode in ('include_diag', 'exclude_diag'):
        for layer_idx in range(depth):
            b = accum[layer_idx, diag_mode]
            dist_h = (b['distance_sum'] / total_images).cpu().tolist()
            ent_h = (b['entropy_nats_sum'] / total_images).cpu().tolist()
            ent_n_h = (b['entropy_norm_sum'] / total_images).cpu().tolist()
            loc_h = (b['local_ratio_sum'] / total_images).cpu().tolist()
            self_h = (b['self_diag_sum'] / total_images).cpu().tolist()
            cls_h = (b['cls_mass_sum'] / total_images).cpu().tolist()

            layer_dist = statistics.mean(dist_h)
            layer_rows.append({
                'run_id': run_dir.name,
                'scope': scope,
                'dataset': dataset,
                'architecture': arch,
                'use_pos_embed': use_pos_embed,
                'ratio': ratio,
                'split_seed': split_seed,
                'train_seed': train_seed,
                'diag_mode': diag_mode,
                'layer': layer_idx,
                'n_val_images': total_images,
                'mean_distance_patches': round(layer_dist, 6),
                'mean_distance_px': round(layer_dist * patch_size, 6),
                'entropy_nats': round(statistics.mean(ent_h), 6),
                'entropy_norm': round(statistics.mean(ent_n_h), 6),
                'local_ratio': round(statistics.mean(loc_h), 6),
                'self_attn_diag': round(statistics.mean(self_h), 6),
                'cls_mass': round(statistics.mean(cls_h), 6),
                'checkpoint_sha256': ckpt_sha,
                'manifest_sha256': m_digest,
            })
            for head_idx in range(num_heads):
                head_rows.append({
                    'run_id': run_dir.name,
                    'scope': scope,
                    'dataset': dataset,
                    'architecture': arch,
                    'use_pos_embed': use_pos_embed,
                    'ratio': ratio,
                    'split_seed': split_seed,
                    'train_seed': train_seed,
                    'diag_mode': diag_mode,
                    'layer': layer_idx,
                    'head': head_idx,
                    'mean_distance_patches': round(dist_h[head_idx], 6),
                    'mean_distance_px': round(dist_h[head_idx] * patch_size, 6),
                    'entropy_nats': round(ent_h[head_idx], 6),
                    'entropy_norm': round(ent_n_h[head_idx], 6),
                    'local_ratio': round(loc_h[head_idx], 6),
                    'self_attn_diag': round(self_h[head_idx], 6),
                    'cls_mass': round(cls_h[head_idx], 6),
                })

    meta = {
        'run_id': run_dir.name,
        'scope': scope,
        'dataset': dataset,
        'architecture': arch,
        'use_pos_embed': use_pos_embed,
        'ratio': ratio,
        'split_seed': split_seed,
        'train_seed': train_seed,
        'checkpoint_path': ckpt_path.as_posix(),
        'checkpoint_sha256': ckpt_sha,
        'manifest_sha256': m_digest,
        'n_val_images': total_images,
        'device': device,
    }
    return layer_rows, head_rows, meta


def discover_rq2_runs(root: Path = Path('.')) -> tuple[list[tuple[Path, str]], list[str]]:
    """Tìm toàn bộ 24 thư mục run chính của RQ2 (10%/100%) cùng 6 thư mục tham chiếu ViT vs ViT-NoPos (50%)."""
    candidates = [
        (root / 'runs/week2_vit_10_seed42', 'rq2_main'),
        (root / 'runs/week2_vit_100_seed42', 'rq2_main'),
        (root / 'runs/week3/vit_10_seed43', 'rq2_main'),
        (root / 'runs/week3/vit_100_seed43', 'rq2_main'),
        (root / 'runs/week3/vit_10_seed44', 'rq2_main'),
        (root / 'runs/week3/vit_100_seed44', 'rq2_main'),
        (root / 'runs/extension/cifar10_vit_conv_10_seed42', 'rq2_main'),
        (root / 'runs/extension/cifar10_vit_conv_100_seed42', 'rq2_main'),
        (root / 'runs/extension/cifar10_vit_conv_10_seed43', 'rq2_main'),
        (root / 'runs/extension/cifar10_vit_conv_100_seed43', 'rq2_main'),
        (root / 'runs/extension/cifar10_vit_conv_10_seed44', 'rq2_main'),
        (root / 'runs/extension/cifar10_vit_conv_100_seed44', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_10_seed42', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_100_seed42', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_conv_10_seed42', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_conv_100_seed42', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_10_seed43', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_100_seed43', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_conv_10_seed43', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_conv_100_seed43', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_10_seed44', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_100_seed44', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_conv_10_seed44', 'rq2_main'),
        (root / 'runs/extension/cifar100_vit_conv_100_seed44', 'rq2_main'),
        (root / 'runs/week2_vit_50_seed42', 'ref_nopos'),
        (root / 'runs/week3/vit_50_seed43', 'ref_nopos'),
        (root / 'runs/week3/vit_50_seed44', 'ref_nopos'),
        (root / 'runs/week3/ablation_vit_50_seed42', 'ref_nopos'),
        (root / 'runs/week3/ablation_vit_50_seed43', 'ref_nopos'),
        (root / 'runs/week3/ablation_vit_50_seed44', 'ref_nopos'),
    ]
    available = []
    missing = []
    for path, scope in candidates:
        if (path / 'best.pt').is_file() and (path / 'config.yaml').is_file():
            available.append((path, scope))
        else:
            missing.append(path.relative_to(root).as_posix())
    return available, missing


def _mean_sd(vals: list[float]) -> tuple[float, float | str]:
    """Tính trung bình và độ lệch chuẩn mẫu làm tròn tới 6 chữ số thập phân."""
    avg = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else ''
    return round(avg, 6), (round(sd, 6) if sd != '' else '')


def summarize_by_layer(layer_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Tổng hợp các chỉ số attention theo tầng qua 3 seed và tính độ chênh ghép cặp ViT-Conv trừ ViT."""
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in layer_rows:
        key = (
            row['scope'], row['dataset'], row['architecture'],
            row['use_pos_embed'], row['ratio'], row['diag_mode'], int(row['layer']),
        )
        grouped[key].append(row)

    summary_rows = []
    for key in sorted(grouped):
        scope, dataset, arch, use_pe, ratio, diag_mode, layer = key
        rows = sorted(grouped[key], key=lambda r: int(r['train_seed']))
        seeds = ','.join(str(r['train_seed']) for r in rows)
        dist_m, dist_sd = _mean_sd([float(r['mean_distance_patches']) for r in rows])
        dist_px_m, dist_px_sd = _mean_sd([float(r['mean_distance_px']) for r in rows])
        ent_m, ent_sd = _mean_sd([float(r['entropy_nats']) for r in rows])
        ent_n_m, ent_n_sd = _mean_sd([float(r['entropy_norm']) for r in rows])
        loc_m, loc_sd = _mean_sd([float(r['local_ratio']) for r in rows])
        self_m, self_sd = _mean_sd([float(r['self_attn_diag']) for r in rows])
        cls_m, cls_sd = _mean_sd([float(r['cls_mass']) for r in rows])
        summary_rows.append({
            'scope': scope,
            'dataset': dataset,
            'architecture': arch,
            'use_pos_embed': use_pe,
            'ratio': ratio,
            'diag_mode': diag_mode,
            'layer': layer,
            'n_seeds': len(rows),
            'seeds': seeds,
            'mean_distance_patches': dist_m,
            'sd_distance_patches': dist_sd,
            'mean_distance_px': dist_px_m,
            'sd_distance_px': dist_px_sd,
            'mean_entropy_nats': ent_m,
            'sd_entropy_nats': ent_sd,
            'mean_entropy_norm': ent_n_m,
            'sd_entropy_norm': ent_n_sd,
            'mean_local_ratio': loc_m,
            'sd_local_ratio': loc_sd,
            'mean_self_attn_diag': self_m,
            'sd_self_attn_diag': self_sd,
            'mean_cls_mass': cls_m,
            'sd_cls_mass': cls_sd,
        })

    by_pair: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in layer_rows:
        if row['scope'] != 'rq2_main' or not row['use_pos_embed']:
            continue
        pkey = (row['dataset'], row['ratio'], int(row['train_seed']), row['diag_mode'], int(row['layer']))
        by_pair[pkey][row['architecture']] = row

    delta_grouped: dict[tuple, list[dict]] = defaultdict(list)
    for (dataset, ratio, seed, diag_mode, layer), models in sorted(by_pair.items()):
        if {'vit', 'vit_conv'} <= models.keys():
            v, vc = models['vit'], models['vit_conv']
            delta_grouped[(dataset, ratio, diag_mode, layer)].append({
                'seed': seed,
                'delta_distance_patches': float(vc['mean_distance_patches']) - float(v['mean_distance_patches']),
                'delta_entropy_norm': float(vc['entropy_norm']) - float(v['entropy_norm']),
                'delta_local_ratio': float(vc['local_ratio']) - float(v['local_ratio']),
                'delta_self_attn_diag': float(vc['self_attn_diag']) - float(v['self_attn_diag']),
                'delta_cls_mass': float(vc['cls_mass']) - float(v['cls_mass']),
            })

    paired_delta_rows = []
    for dataset, ratio, diag_mode, layer in sorted(delta_grouped):
        items = sorted(delta_grouped[(dataset, ratio, diag_mode, layer)], key=lambda x: x['seed'])
        seeds = ','.join(str(x['seed']) for x in items)
        d_dist_m, d_dist_sd = _mean_sd([x['delta_distance_patches'] for x in items])
        d_ent_m, d_ent_sd = _mean_sd([x['delta_entropy_norm'] for x in items])
        d_loc_m, d_loc_sd = _mean_sd([x['delta_local_ratio'] for x in items])
        d_self_m, d_self_sd = _mean_sd([x['delta_self_attn_diag'] for x in items])
        d_cls_m, d_cls_sd = _mean_sd([x['delta_cls_mass'] for x in items])
        paired_delta_rows.append({
            'dataset': dataset,
            'ratio': ratio,
            'diag_mode': diag_mode,
            'layer': layer,
            'n_paired_seeds': len(items),
            'paired_seeds': seeds,
            'delta_distance_patches_mean': d_dist_m,
            'delta_distance_patches_sd': d_dist_sd,
            'delta_entropy_norm_mean': d_ent_m,
            'delta_entropy_norm_sd': d_ent_sd,
            'delta_local_ratio_mean': d_loc_m,
            'delta_local_ratio_sd': d_loc_sd,
            'delta_self_attn_diag_mean': d_self_m,
            'delta_self_attn_diag_sd': d_self_sd,
            'delta_cls_mass_mean': d_cls_m,
            'delta_cls_mass_sd': d_cls_sd,
        })
    return summary_rows, paired_delta_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Xuất danh sách từ điển ra tệp CSV nếu danh sách không rỗng."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Quét 30 checkpoint ViT/ViT-Conv trên tập validation và xuất bảng phân tích attention theo tầng."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--out-dir', type=Path, default=Path('results/extension/attention'))
    args = parser.parse_args()

    available, missing = discover_rq2_runs()
    all_layer_rows: list[dict] = []
    all_head_rows: list[dict] = []
    provenance: list[dict] = []

    for run_dir, scope in available:
        print(f'[attention_rq2] evaluating {run_dir.as_posix()} ({scope}) on {args.device} ...', flush=True)
        l_rows, h_rows, meta = evaluate_run_attention(
            run_dir, device=args.device, batch_size=args.batch_size, scope=scope
        )
        all_layer_rows.extend(l_rows)
        all_head_rows.extend(h_rows)
        provenance.append(meta)

    summary_rows, paired_delta_rows = summarize_by_layer(all_layer_rows)
    uniform = uniform_attention_baseline()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / 'per_run_layer_metrics.csv', all_layer_rows)
    _write_csv(args.out_dir / 'per_run_head_metrics.csv', all_head_rows)
    _write_csv(args.out_dir / 'summary_by_layer.csv', summary_rows)
    _write_csv(args.out_dir / 'paired_stem_deltas_by_layer.csv', paired_delta_rows)

    payload = {
        'protocol': {
            'split': 'val',
            'n_val_images': 5000,
            'grid': [8, 8],
            'patch_size': 4,
            'chebyshev_radius': 1,
            'diag_modes': ['include_diag', 'exclude_diag'],
            'distance_unit': 'patch_grid_cells (and px = 4 * cells)',
        },
        'uniform_baseline': uniform,
        'evaluated_runs': len(provenance),
        'missing_runs': missing,
        'provenance': provenance,
    }
    (args.out_dir / 'attention_rq2_summary.json').write_text(
        json.dumps(payload, indent=2), encoding='utf-8'
    )
    print(json.dumps({
        'evaluated_runs': len(provenance),
        'missing_runs': missing,
        'out_dir': args.out_dir.as_posix(),
    }, indent=2))


if __name__ == '__main__':
    main()
