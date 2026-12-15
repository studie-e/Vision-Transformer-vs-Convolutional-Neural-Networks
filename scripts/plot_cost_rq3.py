# Người phụ trách: Minh (vẽ biểu đồ chi phí tính toán RQ3 từ cost_benchmark.csv).
"""Sinh biểu đồ so sánh chi phí tính toán RQ3 (ResNet, ViT, ViT-Conv) từ cost_benchmark.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


CSV_PATH = Path('results/extension/registry/cost_benchmark.csv')
OUT_STEM = Path('results/extension/registry/rq3_cost_comparison')


def _fmt_vn(val: float, decimals: int = 2, signed: bool = False) -> str:
    fmt = f'{val:+.{decimals}f}' if signed else f'{val:.{decimals}f}'
    return fmt.replace('.', ',')


def _load_lookup(csv_path: Path) -> dict[tuple[str, str, str, int], dict[str, str]]:
    with csv_path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    return {
        (r['dataset'], r['architecture'], r['mode'], int(r['batch_size'])): r
        for r in rows
    }


def plot_rq3_cost(csv_path: Path = CSV_PATH, out_stem: Path = OUT_STEM) -> None:
    data = _load_lookup(csv_path)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4), facecolor='white')
    for ax in axes.flat:
        ax.set_facecolor('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#475569')
        ax.spines['bottom'].set_color('#475569')
        ax.grid(True, axis='y', linestyle='--', linewidth=0.7, color='#CBD5E1', alpha=0.8)
        ax.set_axisbelow(True)

    # --- Panel A: % tăng thêm của ViT-Conv so với ViT (biểu đồ ngang tránh đè nhãn) ---
    ax_a = axes[0, 0]
    ax_a.grid(False)
    ax_a.grid(True, axis='x', linestyle='--', linewidth=0.7, color='#CBD5E1', alpha=0.8)
    cat_labels = ['Tham số', 'MACs', 'VRAM Train\n(B=128)', 'Trễ Infer\n(B=128)', 'Bước Train\n(B=128)']
    deltas: dict[str, list[float]] = {}
    for ds in ('cifar10', 'cifar100'):
        v_inf = data[(ds, 'vit', 'infer', 128)]
        vc_inf = data[(ds, 'vit_conv', 'infer', 128)]
        v_trn = data[(ds, 'vit', 'train_step', 128)]
        vc_trn = data[(ds, 'vit_conv', 'train_step', 128)]
        deltas[ds] = [
            (float(vc_inf['params']) - float(v_inf['params'])) / float(v_inf['params']) * 100.0,
            (float(vc_inf['macs']) - float(v_inf['macs'])) / float(v_inf['macs']) * 100.0,
            (float(vc_trn['peak_memory_allocated_mb']) - float(v_trn['peak_memory_allocated_mb'])) / float(v_trn['peak_memory_allocated_mb']) * 100.0,
            (float(vc_inf['latency_ms_mean']) - float(v_inf['latency_ms_mean'])) / float(v_inf['latency_ms_mean']) * 100.0,
            (float(vc_trn['latency_ms_mean']) - float(v_trn['latency_ms_mean'])) / float(v_trn['latency_ms_mean']) * 100.0,
        ]

    y_a = np.arange(len(cat_labels))
    h_a = 0.36
    b1 = ax_a.barh(y_a - h_a / 2, deltas['cifar10'], h_a, label='CIFAR-10', color='#334155', edgecolor='#0F172A', linewidth=0.7)
    b2 = ax_a.barh(y_a + h_a / 2, deltas['cifar100'], h_a, label='CIFAR-100', color='#94A3B8', edgecolor='#334155', linewidth=0.7)
    for bars in (b1, b2):
        for idx_bar, bar in enumerate(bars):
            w = bar.get_width()
            dec = 2 if idx_bar in (0, 1) else 1
            ax_a.text(
                w + 0.55, bar.get_y() + bar.get_height() / 2,
                f"{_fmt_vn(w, dec, signed=True)}%",
                ha='left', va='center', fontsize=8.0, fontweight='bold', color='#0F172A',
            )
    ax_a.set_title('(a) Chi phí tăng thêm của ViT-Conv so với ViT (%)', fontsize=10.2, fontweight='bold', color='#0F172A', pad=8)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(cat_labels, fontsize=8.5, color='#1E293B')
    ax_a.invert_yaxis()
    ax_a.set_xlabel('Mức tăng (%)', fontsize=8.8, color='#1E293B')
    ax_a.set_xlim(0, 39.5)
    ax_a.legend(frameon=False, fontsize=8.4, loc='upper right')

    # Cấu hình chung cho 3 biểu đồ đối chiếu 3 mô hình
    arch_specs = [
        ('resnet', 'ResNet (~40,8M MACs)', '#64748B', '#334155'),
        ('vit', 'ViT (~20,3M MACs)', '#DBEAFE', '#1D4ED8'),
        ('vit_conv', 'ViT-Conv (~21,2M MACs)', '#FEE2E2', '#B91C1C'),
    ]
    ds_keys = [('cifar10', 'CIFAR-10'), ('cifar100', 'CIFAR-100')]
    x_ds = np.arange(len(ds_keys))
    w_m = 0.24

    def _draw_grouped(ax, mode: str, batch: int, col: str, title: str, ylabel: str, ylim_top: float, decimals: int) -> None:
        for idx, (arch, lbl, fc, ec) in enumerate(arch_specs):
            vals = [float(data[(ds, arch, mode, batch)][col]) for ds, _ in ds_keys]
            offset = (idx - 1) * (w_m + 0.02)
            bars = ax.bar(x_ds + offset, vals, w_m, label=lbl, color=fc, edgecolor=ec, linewidth=1.2)
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2, h + ylim_top * 0.02,
                    _fmt_vn(h, decimals),
                    ha='center', va='bottom', fontsize=8.2, fontweight='bold', color='#0F172A',
                )
        ax.set_title(title, fontsize=10.2, fontweight='bold', color='#0F172A', pad=8)
        ax.set_xticks(x_ds)
        ax.set_xticklabels([lbl for _, lbl in ds_keys], fontsize=9.0, fontweight='bold', color='#1E293B')
        ax.set_ylabel(ylabel, fontsize=8.8, color='#1E293B')
        ax.set_ylim(0, ylim_top)

    _draw_grouped(
        axes[0, 1], 'infer', 128, 'latency_ms_mean',
        '(b) Độ trễ suy luận (B = 128, ms/lô)', 'Thời gian (ms / lô)', 2.85, 2,
    )
    _draw_grouped(
        axes[1, 0], 'train_step', 128, 'latency_ms_mean',
        '(c) Thời gian 1 bước huấn luyện (B = 128, ms/bước)', 'Thời gian (ms / bước)', 12.2, 2,
    )
    _draw_grouped(
        axes[1, 1], 'train_step', 128, 'peak_memory_allocated_mb',
        '(d) Bộ nhớ GPU đỉnh khi huấn luyện (B = 128, MiB)', 'Bộ nhớ cấp phát đỉnh (MiB)', 385.0, 1,
    )

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='upper center', ncol=3, frameon=False,
        fontsize=9.0, bbox_to_anchor=(0.5, 0.955),
    )
    fig.suptitle(
        'Chi phí thực đo trên GPU CUDA (FP32, 300 vòng đồng bộ sau 50 vòng làm nóng)',
        fontsize=11.8, fontweight='bold', color='#0F172A', y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925])

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=240, facecolor='white', bbox_inches='tight')
    fig.savefig(out_stem.with_suffix('.pdf'), facecolor='white', bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    plot_rq3_cost()
    print('Saved', OUT_STEM.with_suffix('.png').as_posix(), 'and .pdf')


if __name__ == '__main__':
    main()
