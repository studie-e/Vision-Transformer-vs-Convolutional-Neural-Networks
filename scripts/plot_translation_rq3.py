# Người phụ trách: Hiền (vẽ biểu đồ đối chiếu độ bền dịch ảnh ViT vs ViT-Conv từ translation_summary.csv).
"""Sinh biểu đồ đối chiếu độ bền dịch ảnh 1, 2, 4 pixel giữa ViT và ViT-Conv (3 seed) cho RQ3."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


CSV_PATH = Path('results/extension/seed_validation/translation_summary.csv')
OUT_STEM = Path('results/extension/seed_validation/rq3_translation_robustness')


def _fmt_vn(val: float, decimals: int = 2, signed: bool = False) -> str:
    fmt = f'{val:+.{decimals}f}' if signed else f'{val:.{decimals}f}'
    return fmt.replace('.', ',')


def _load_summary(csv_path: Path) -> dict[tuple[str, str, int, str], tuple[float, float]]:
    with csv_path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    return {
        (r['dataset'], r['ratio'], int(r['pixels']), r['metric']): (float(r['mean']), float(r['sample_sd']))
        for r in rows
    }


def plot_rq3_translation(csv_path: Path = CSV_PATH, out_stem: Path = OUT_STEM) -> None:
    data = _load_summary(csv_path)
    px = np.array([1.0, 2.0, 4.0])

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4), facecolor='white')
    for ax in axes.flat:
        ax.set_facecolor('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#475569')
        ax.spines['bottom'].set_color('#475569')
        ax.grid(True, linestyle='--', linewidth=0.7, color='#CBD5E1', alpha=0.8)
        ax.set_axisbelow(True)
        ax.axvline(4.0, color='#94A3B8', linestyle=':', linewidth=1.1, zorder=1)

    series_drop = [
        ('0.10', 'vit_drop_pp', 'ViT (10%)', '#1D4ED8', '--', 'o', -0.06),
        ('0.10', 'conv_drop_pp', 'ViT-Conv (10%)', '#B91C1C', '--', 's', +0.06),
        ('1.00', 'vit_drop_pp', 'ViT (100%)', '#1D4ED8', '-', 'o', -0.03),
        ('1.00', 'conv_drop_pp', 'ViT-Conv (100%)', '#B91C1C', '-', 's', +0.03),
    ]
    series_cons = [
        ('0.10', 'vit_consistency', 'ViT (10%)', '#1D4ED8', '--', 'o', -0.06),
        ('0.10', 'conv_consistency', 'ViT-Conv (10%)', '#B91C1C', '--', 's', +0.06),
        ('1.00', 'vit_consistency', 'ViT (100%)', '#1D4ED8', '-', 'o', -0.03),
        ('1.00', 'conv_consistency', 'ViT-Conv (100%)', '#B91C1C', '-', 's', +0.03),
    ]

    datasets = [('cifar10', 'CIFAR-10', '(a)', '(c)'), ('cifar100', 'CIFAR-100', '(b)', '(d)')]

    for col_idx, (ds_key, ds_lbl, tag_top, tag_bot) in enumerate(datasets):
        # Hàng trên: Accuracy Drop (pp) — thấp hơn là bền hơn
        ax_top = axes[0, col_idx]
        ax_top.axhline(0.0, color='#64748B', linewidth=0.9)
        for ratio, metric, lbl, color, ls, marker, dx in series_drop:
            ys = [data[(ds_key, ratio, int(p), metric)][0] for p in px]
            sds = [data[(ds_key, ratio, int(p), metric)][1] for p in px]
            ax_top.errorbar(
                px + dx, ys, yerr=sds, label=lbl, color=color, linestyle=ls,
                marker=marker, markersize=5.5, linewidth=1.9, capsize=3, zorder=3,
            )

        # Ghi chú hiệu mức giảm tại mốc 4 px (cả 12/12 cặp dương)
        d10, _ = data[(ds_key, '0.10', 4, 'conv_minus_vit_drop_pp')]
        d100, _ = data[(ds_key, '1.00', 4, 'conv_minus_vit_drop_pp')]
        note_box = f"Tại 4 px (ViT-Conv − ViT):\n10%: {_fmt_vn(d10, 2, True)} điểm\n100%: {_fmt_vn(d100, 2, True)} điểm"
        ax_top.text(
            0.04, 0.94, note_box, transform=ax_top.transAxes, va='top', ha='left',
            fontsize=8.1, fontweight='bold', color='#0F172A',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='#FEF2F2', edgecolor='#DC2626', linewidth=0.9),
        )
        ax_top.set_title(f'{tag_top} {ds_lbl} — Mức giảm Accuracy (thấp hơn là bền hơn)',
                         fontsize=9.9, fontweight='bold', color='#0F172A', pad=8)
        ax_top.set_xticks([1, 2, 4])
        ax_top.set_xticklabels(['1 px', '2 px', '4 px (1 patch)'], fontsize=8.8, color='#1E293B')
        if col_idx == 0:
            ax_top.set_ylabel('Accuracy gốc − sau dịch (điểm %)', fontsize=8.8, color='#1E293B')
        ax_top.set_ylim(-0.35, 4.35)

        # Hàng dưới: Prediction Consistency (%) — cao hơn là ổn định hơn
        ax_bot = axes[1, col_idx]
        for ratio, metric, lbl, color, ls, marker, dx in series_cons:
            ys = [data[(ds_key, ratio, int(p), metric)][0] * 100.0 for p in px]
            sds = [data[(ds_key, ratio, int(p), metric)][1] * 100.0 for p in px]
            ax_bot.errorbar(
                px + dx, ys, yerr=sds, label=lbl, color=color, linestyle=ls,
                marker=marker, markersize=5.5, linewidth=1.9, capsize=3, zorder=3,
            )
        ax_bot.text(
            0.03, 0.04,
            '1–2 px: ViT-Conv giữ nhãn cao hơn · 4 px: đảo chiều (ViT-Conv < ViT)',
            transform=ax_bot.transAxes, va='bottom', ha='left',
            fontsize=7.7, color='#1E293B',
            bbox=dict(boxstyle='round,pad=0.28', facecolor='#F8FAFC', edgecolor='#94A3B8', linewidth=0.8),
        )
        ax_bot.set_title(f'{tag_bot} {ds_lbl} — Tỷ lệ giữ nguyên nhãn dự đoán (%)',
                         fontsize=9.9, fontweight='bold', color='#0F172A', pad=8)
        ax_bot.set_xticks([1, 2, 4])
        ax_bot.set_xticklabels(['1 px', '2 px', '4 px (1 patch)'], fontsize=8.8, color='#1E293B')
        ax_bot.set_xlabel('Độ dịch ảnh (4 hướng, reflect padding)', fontsize=8.8, color='#1E293B')
        if col_idx == 0:
            ax_bot.set_ylabel('Consistency (%)', fontsize=8.8, color='#1E293B')

    axes[1, 0].set_ylim(69.8, 90.8)
    axes[1, 1].set_ylim(57.8, 80.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='upper center', ncol=4, frameon=False,
        fontsize=9.0, bbox_to_anchor=(0.5, 0.955),
    )
    fig.suptitle(
        'Độ bền khi dịch ảnh: ViT vs ViT-Conv (5.000 ảnh validation · trung bình ± SD qua 3 seed)',
        fontsize=11.6, fontweight='bold', color='#0F172A', y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925])

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=240, facecolor='white', bbox_inches='tight')
    fig.savefig(out_stem.with_suffix('.pdf'), facecolor='white', bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    plot_rq3_translation()
    print('Saved', OUT_STEM.with_suffix('.png').as_posix(), 'and .pdf')


if __name__ == '__main__':
    main()
