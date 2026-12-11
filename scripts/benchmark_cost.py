# Người phụ trách: Minh (đo chi phí tính toán RQ3: tham số, MACs/FLOPs, latency, throughput và peak memory trên cùng GPU).
"""Benchmark parameters, MACs/FLOPs, latency, throughput, and peak memory on a single device."""

from __future__ import annotations

import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import statistics
import time

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
import yaml

from scripts.extension_registry import EXPECTED_PARAMS
from scripts.reproduce_week4 import write_csv
from src.models.resnet import count_parameters
from src.train import factory, seed_everything

DEFAULT_TARGETS: tuple[tuple[str, str, Path], ...] = (
    ('cifar10', 'resnet', Path('runs/week3/resnet_100_seed43/config.yaml')),
    ('cifar10', 'vit', Path('runs/week3/vit_100_seed43/config.yaml')),
    ('cifar10', 'vit_conv', Path('configs/extension/runs/cifar10_vit_conv_100_seed43.yaml')),
    ('cifar100', 'resnet', Path('configs/extension/runs/cifar100_resnet_100_seed43.yaml')),
    ('cifar100', 'vit', Path('configs/extension/runs/cifar100_vit_100_seed43.yaml')),
    ('cifar100', 'vit_conv', Path('configs/extension/runs/cifar100_vit_conv_100_seed43.yaml')),
)

DEFAULT_REGIMES: tuple[tuple[str, int], ...] = (
    ('infer', 1),
    ('infer', 128),
    ('train_step', 128),
)

UNCOUNTED_OPS_BY_ARCH: dict[str, tuple[str, ...]] = {
    'resnet': ('BatchNorm2d', 'ReLU', 'AdaptiveAvgPool2d', 'elementwise residual addition'),
    'vit': (
        'LayerNorm', 'GELU', 'Dropout', 'Softmax',
        'elementwise attention scaling', 'positional embedding addition', 'residual additions',
    ),
    'vit_conv': (
        'BatchNorm2d', 'LayerNorm', 'GELU', 'Dropout', 'Softmax',
        'elementwise attention scaling', 'positional embedding addition', 'residual additions',
    ),
}

BENCHMARK_CSV_FIELDS = [
    'dataset', 'architecture', 'config_path', 'params', 'flops', 'macs',
    'mflops', 'mmacs', 'mode', 'batch_size', 'device', 'precision',
    'warmup_iters', 'measure_iters',
    'latency_ms_mean', 'latency_ms_std', 'latency_ms_median', 'latency_ms_p95',
    'latency_per_image_ms', 'throughput_img_s',
    'model_memory_mb', 'peak_memory_allocated_mb', 'peak_memory_reserved_mb',
    'uncounted_ops',
]


def count_model_flops(
    model: nn.Module,
    architecture: str = '',
    input_shape: tuple[int, int, int, int] = (1, 3, 32, 32),
) -> dict:
    """Count forward FLOPs and MACs (1 MAC = 2 FLOPs) via PyTorch FlopCounterMode on CPU."""
    was_training = model.training
    cpu_model = model.to('cpu').eval()
    x = torch.randn(*input_shape, dtype=torch.float32)
    with FlopCounterMode(display=False) as fcm:
        with torch.no_grad():
            _ = cpu_model(x)
    flops = int(fcm.get_total_flops())
    macs = flops // 2
    op_flops = {str(k): int(v) for k, v in fcm.get_flop_counts().get('Global', {}).items()}
    model.train(was_training)
    return {
        'flops': flops,
        'macs': macs,
        'mflops': round(flops / 1e6, 4),
        'mmacs': round(macs / 1e6, 4),
        'op_flops': op_flops,
        'uncounted_ops': list(UNCOUNTED_OPS_BY_ARCH.get(architecture, ())),
    }


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """Create the exact SGD or AdamW optimizer used in src/train.py."""
    settings = config['training']
    name = settings.get('optimizer', 'sgd')
    if name == 'sgd':
        return torch.optim.SGD(
            model.parameters(),
            lr=settings['lr'],
            momentum=settings.get('momentum', 0.9),
            weight_decay=settings.get('weight_decay', 0),
        )
    if name == 'adamw':
        return torch.optim.AdamW(
            model.parameters(),
            lr=settings['lr'],
            weight_decay=settings.get('weight_decay', 0),
        )
    raise ValueError(f'Unsupported optimizer: {name}')


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError('Cannot compute percentile of empty sequence')
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _hardware_specs(device: torch.device) -> dict:
    """Return hardware and PyTorch determinism configuration without GPU marketing names."""
    specs = {
        'device': device.type,
        'os': platform.platform(),
        'python': platform.python_version(),
        'torch': str(torch.__version__),
        'cuda_runtime': torch.version.cuda,
        'cudnn_version': torch.backends.cudnn.version() if device.type == 'cuda' else None,
        'precision': 'fp32',
        'amp': False,
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'matmul_allow_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
        'cudnn_allow_tf32': bool(torch.backends.cudnn.allow_tf32),
        'cudnn_benchmark': bool(torch.backends.cudnn.benchmark),
        'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
        'deterministic_algorithms': bool(torch.are_deterministic_algorithms_enabled()),
    }
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        specs.update({
            'gpu_vram_mib': round(props.total_memory / (1024 ** 2), 2),
            'cuda_compute_capability': f'{props.major}.{props.minor}',
            'gpu_multiprocessors': int(props.multi_processor_count),
        })
    return specs


def measure_mode(
    config: dict,
    *,
    mode: str,
    batch_size: int,
    device: str = 'cuda',
    warmup_iters: int = 50,
    measure_iters: int = 300,
    seed: int = 43,
) -> dict:
    """Measure latency, throughput, and peak device memory for one model and execution mode."""
    if mode not in ('infer', 'train_step'):
        raise ValueError(f"mode must be 'infer' or 'train_step', got {mode!r}")
    if batch_size < 1 or warmup_iters < 0 or measure_iters < 1:
        raise ValueError('batch_size and measure_iters must be >= 1; warmup_iters >= 0')

    torch_device = torch.device(device)
    if torch_device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested for cost benchmark but no CUDA device is available')

    seed_everything(seed)
    model = None
    optimizer = None
    images = None
    labels = None

    try:
        if torch_device.type == 'cuda':
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(torch_device)

        model = factory(config['model']['factory'])(config).to(torch_device)
        model_memory_mb = (
            torch.cuda.memory_allocated(torch_device) / (1024 ** 2)
            if torch_device.type == 'cuda' else 0.0
        )

        num_classes = int(config['model']['kwargs'].get('num_classes', 10))
        images = torch.randn(batch_size, 3, 32, 32, device=torch_device, dtype=torch.float32)
        labels = torch.randint(0, num_classes, (batch_size,), device=torch_device, dtype=torch.long)

        if mode == 'infer':
            model.eval()

            def run_once() -> None:
                with torch.no_grad():
                    _ = model(images)
        else:
            model.train()
            optimizer = build_optimizer(model, config)

            def run_once() -> None:
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = nn.functional.cross_entropy(logits, labels)
                loss.backward()
                optimizer.step()

        for _ in range(warmup_iters):
            run_once()

        if torch_device.type == 'cuda':
            torch.cuda.synchronize(torch_device)
            torch.cuda.reset_peak_memory_stats(torch_device)

        latencies_ms: list[float] = []
        if torch_device.type == 'cuda':
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            for _ in range(measure_iters):
                start_event.record()
                run_once()
                end_event.record()
                torch.cuda.synchronize(torch_device)
                latencies_ms.append(float(start_event.elapsed_time(end_event)))
            peak_alloc_mb = torch.cuda.max_memory_allocated(torch_device) / (1024 ** 2)
            peak_res_mb = torch.cuda.max_memory_reserved(torch_device) / (1024 ** 2)
        else:
            for _ in range(measure_iters):
                t0 = time.perf_counter()
                run_once()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            peak_alloc_mb = 0.0
            peak_res_mb = 0.0

        mean_ms = statistics.mean(latencies_ms)
        std_ms = statistics.stdev(latencies_ms) if len(latencies_ms) > 1 else 0.0
        median_ms = statistics.median(latencies_ms)
        p95_ms = _percentile(latencies_ms, 95.0)
        return {
            'latency_ms_mean': round(mean_ms, 4),
            'latency_ms_std': round(std_ms, 4),
            'latency_ms_median': round(median_ms, 4),
            'latency_ms_p95': round(p95_ms, 4),
            'latency_per_image_ms': round(mean_ms / batch_size, 5),
            'throughput_img_s': round(batch_size * 1000.0 / mean_ms, 2),
            'model_memory_mb': round(model_memory_mb, 3),
            'peak_memory_allocated_mb': round(peak_alloc_mb, 3),
            'peak_memory_reserved_mb': round(peak_res_mb, 3),
        }
    finally:
        del optimizer, model, images, labels
        gc.collect()
        if torch_device.type == 'cuda':
            torch.cuda.empty_cache()


def run_cost_benchmark(
    *,
    device: str = 'cuda',
    warmup_iters: int = 50,
    measure_iters: int = 300,
    seed: int = 43,
    out_dir: Path = Path('results/extension/registry'),
    targets: tuple[tuple[str, str, Path], ...] = DEFAULT_TARGETS,
    regimes: tuple[tuple[str, int], ...] = DEFAULT_REGIMES,
) -> dict:
    """Run the full RQ3 cost benchmark across locked configs and write CSV + JSON reports."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    torch_device = torch.device(device)
    if torch_device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested for cost benchmark but unavailable')

    rows: list[dict] = []
    model_summaries: dict[str, dict] = {}

    for dataset, arch, config_path in targets:
        cfg = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
        model = factory(cfg['model']['factory'])(cfg)
        params = count_parameters(model)
        expected = EXPECTED_PARAMS.get((dataset, arch))
        if expected is not None and params != expected:
            raise ValueError(f'{config_path}: expected {expected} params, got {params}')

        flop_info = count_model_flops(model, architecture=arch)
        del model

        key = f'{dataset}_{arch}'
        model_summaries[key] = {
            'dataset': dataset,
            'architecture': arch,
            'config_path': Path(config_path).as_posix(),
            'params': params,
            **flop_info,
        }

        for mode, batch_size in regimes:
            stats = measure_mode(
                cfg,
                mode=mode,
                batch_size=batch_size,
                device=device,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                seed=seed,
            )
            row = {
                'dataset': dataset,
                'architecture': arch,
                'config_path': Path(config_path).as_posix(),
                'params': params,
                'flops': flop_info['flops'],
                'macs': flop_info['macs'],
                'mflops': flop_info['mflops'],
                'mmacs': flop_info['mmacs'],
                'mode': mode,
                'batch_size': batch_size,
                'device': torch_device.type,
                'precision': 'fp32',
                'warmup_iters': warmup_iters,
                'measure_iters': measure_iters,
                **stats,
                'uncounted_ops': '; '.join(flop_info['uncounted_ops']),
            }
            rows.append(row)
            print(
                f"[COST] {key:18s} | {mode:10s} B={batch_size:3d} | "
                f"{stats['latency_ms_mean']:7.3f} ms/batch ({stats['throughput_img_s']:9.1f} img/s) | "
                f"peak_alloc={stats['peak_memory_allocated_mb']:6.2f} MiB",
                flush=True,
            )

    for ds in {item['dataset'] for item in model_summaries.values()}:
        vit_key = f'{ds}_vit'
        if vit_key not in model_summaries:
            continue
        vit_params = model_summaries[vit_key]['params']
        vit_macs = model_summaries[vit_key]['macs']
        for item in model_summaries.values():
            if item['dataset'] == ds:
                item['params_delta_pct_vs_vit'] = round((item['params'] - vit_params) * 100.0 / vit_params, 2)
                item['macs_delta_pct_vs_vit'] = round((item['macs'] - vit_macs) * 100.0 / vit_macs, 2)

    protocol = {
        'measured_utc': datetime.now(timezone.utc).isoformat(),
        'seed': seed,
        'input_shape_hw': [32, 32],
        'synthetic_input_on_device': True,
        'dataloader_included': False,
        'warmup_iters': warmup_iters,
        'measure_iters': measure_iters,
        'timing_method': (
            'torch.cuda.Event(enable_timing=True) + torch.cuda.synchronize() per iteration'
            if torch_device.type == 'cuda' else 'time.perf_counter() per iteration'
        ),
        'memory_measurement': (
            'torch.cuda.reset_peak_memory_stats() after warmup; max_memory_allocated / max_memory_reserved over measured loop'
            if torch_device.type == 'cuda' else 'not applicable on cpu (reported as 0.0)'
        ),
        'flop_counting_convention': 'torch.utils.flop_counter.FlopCounterMode (batch=1, 3x32x32, 1 MAC = 2 FLOPs)',
        'uncounted_ops_by_architecture': {k: list(v) for k, v in UNCOUNTED_OPS_BY_ARCH.items()},
        **_hardware_specs(torch_device),
    }

    csv_path = out_path / 'cost_benchmark.csv'
    write_csv(csv_path, rows, BENCHMARK_CSV_FIELDS)
    json_path = out_path / 'cost_benchmark.json'
    report = {
        'protocol': protocol,
        'summary_by_model': model_summaries,
        'rows': rows,
    }
    json_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--iters', type=int, default=300)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--out-dir', type=Path, default=Path('results/extension/registry'))
    args = parser.parse_args()

    run_cost_benchmark(
        device=args.device,
        warmup_iters=args.warmup,
        measure_iters=args.iters,
        seed=args.seed,
        out_dir=args.out_dir,
    )


if __name__ == '__main__':
    main()
