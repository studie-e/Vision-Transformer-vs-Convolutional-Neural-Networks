# Người đóng góp: Lan Anh (vẽ sơ đồ so sánh ViT vs ViT-Conv, hình Δ theo tỷ lệ từ bảng Hiền và hình attention theo layer).
"""Generate publication-ready figures for Lan Anh's extension deliverables from verified CSVs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path('results/extension/attention')


def _load_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def plot_attention_by_layer(
    summary_csv: Path = OUT_DIR / 'summary_by_layer.csv',
    meta_json: Path = OUT_DIR / 'attention_rq2_summary.json',
    out_stem: Path = OUT_DIR / 'attention_by_layer_3seed',
) -> None:
    rows = _load_csv(summary_csv)
    meta = json.loads(meta_json.read_text(encoding='utf-8'))
    uniform = meta['uniform_baseline']['include_diag']

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharex=True)
    datasets = [('cifar10', 'CIFAR-10'), ('cifar100', 'CIFAR-100')]
    metrics = [
        ('mean_distance_patches', 'sd_distance_patches', 'Mean Attention Distance (patch)', 'mean_distance_patches'),
        ('mean_entropy_norm', 'sd_entropy_norm', 'Normalized Entropy (H / ln 64)', 'entropy_norm'),
        ('mean_local_ratio', 'sd_local_ratio', 'Local Attention Ratio (Chebyshev ≤ 1)', 'local_ratio'),
    ]
    styles = [
        ('vit', '0.10', 'ViT 10%', '#1f77b4', '--', 'o'),
        ('vit_conv', '0.10', 'ViT-Conv 10%', '#d62728', '--', 's'),
        ('vit', '1.00', 'ViT 100%', '#1f77b4', '-', 'o'),
        ('vit_conv', '1.00', 'ViT-Conv 100%', '#d62728', '-', 's'),
    ]
    layers = [0, 1, 2, 3]

    for row_idx, (ds_key, ds_label) in enumerate(datasets):
        for col_idx, (m_col, sd_col, ylabel, u_key) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            for arch, ratio, label, color, ls, marker in styles:
                sub = [
                    r for r in rows
                    if r['scope'] == 'rq2_main'
                    and r['dataset'] == ds_key
                    and r['architecture'] == arch
                    and r['ratio'] == ratio
                    and r['diag_mode'] == 'include_diag'
                ]
                sub.sort(key=lambda r: int(r['layer']))
                y = [float(r[m_col]) for r in sub]
                yerr = [float(r[sd_col]) if r[sd_col] != '' else 0.0 for r in sub]
                ax.errorbar(
                    layers, y, yerr=yerr, label=label, color=color,
                    linestyle=ls, marker=marker, linewidth=2.0, markersize=5.5, capsize=3,
                )
            ax.axhline(
                uniform[u_key], color='#555555', linestyle=':', linewidth=1.3,
                label='Uniform baseline' if (row_idx == 0 and col_idx == 0) else None,
            )
            ax.grid(True, linestyle='--', alpha=0.35)
            ax.set_xticks(layers)
            ax.set_xticklabels([f'L{i}' for i in layers])
            if row_idx == 0:
                ax.set_title(ylabel, fontsize=10.5, fontweight='bold')
            if col_idx == 0:
                ax.set_ylabel(f'{ds_label}\n{ylabel.split(" (")[0]}', fontsize=9.5, fontweight='bold')
            if row_idx == 1:
                ax.set_xlabel('Transformer Encoder Layer', fontsize=9.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        'Patch-to-Patch Attention theo Layer (n=3 seed: 42, 43, 44 · include_diag · 5.000 ảnh val)',
        fontsize=12, fontweight='bold', y=1.03,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_stem.with_suffix('.png'), dpi=180, bbox_inches='tight')
    fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_stem_delta_vs_ratio(
    rq1_csv: Path = Path('results/extension/seed_validation/rq1_effects.csv'),
    out_stem: Path = OUT_DIR / 'stem_delta_vs_ratio',
) -> None:
    rows = _load_csv(rq1_csv)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    x_pos = np.array([0, 1, 2])
    ratio_keys = [('delta_0.10', '10%\n(4.500)'), ('delta_0.50', '50%\n(22.500)'), ('delta_1.00', '100%\n(45.000)')]
    seed_styles = [
        ('seed_42_pp', 'Seed 42', '#2ca02c', '^', -0.10),
        ('seed_43_pp', 'Seed 43', '#1f77b4', 'o', 0.00),
        ('seed_44_pp', 'Seed 44', '#ff7f0e', 'D', 0.10),
    ]

    for ax, (ds_key, ds_label) in zip(axes, [('cifar10', 'CIFAR-10 (Validation)'), ('cifar100', 'CIFAR-100 (Validation)')]):
        ds_rows = {r['metric']: r for r in rows if r['dataset'] == ds_key and r['split'] == 'val'}
        means = [float(ds_rows[k]['mean_pp']) for k, _ in ratio_keys]
        sds = [float(ds_rows[k]['sd_pp']) for k, _ in ratio_keys]

        ax.axhline(0.0, color='#333333', linestyle='--', linewidth=1.2)
        ax.errorbar(
            x_pos, means, yerr=sds, color='#222222', linewidth=2.2,
            marker='s', markersize=6.5, capsize=5, label='Mean ± SD (n=3)', zorder=4,
        )
        for s_col, s_lbl, color, marker, dx in seed_styles:
            vals = [float(ds_rows[k][s_col]) for k, _ in ratio_keys]
            ax.scatter(x_pos + dx, vals, color=color, marker=marker, s=55, alpha=0.9, label=s_lbl, zorder=5)

        for xi, m, sd in zip(x_pos, means, sds):
            # Đặt nhãn ở phía trên thanh sai số (nhích đủ xa để không đè các điểm seed)
            y_text = m + sd + 0.36 if m >= 0 else m - sd - 0.42
            if ds_key == 'cifar10' and xi == 0:
                y_text = m + sd + 0.36  # tránh đè điểm seed 44 (-2.54)
            ax.text(xi, y_text, f'{m:+.2f}±{sd:.2f}',
                    ha='center', va='center', fontsize=8.5, fontweight='bold', color='#111111')

        inter = ds_rows['interaction']
        i_mean, i_sd = float(inter['mean_pp']), float(inter['sd_pp'])
        note = f"I = Δ(10%) − Δ(100%) = {i_mean:+.2f} ± {i_sd:.2f} pp"
        box_color = '#e8f5e9' if i_mean > 0 else '#fff3e0'
        ax.text(
            0.03, 0.05, note, transform=ax.transAxes, fontsize=9, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.35', facecolor=box_color, edgecolor='#666666', alpha=0.95),
        )
        ax.set_title(ds_label, fontsize=11, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels([lbl for _, lbl in ratio_keys])
        ax.set_xlabel('Tỷ lệ dữ liệu huấn luyện')
        ax.grid(True, axis='y', linestyle='--', alpha=0.35)

    axes[0].set_ylabel('Δ = Accuracy(ViT-Conv) − Accuracy(ViT) (điểm %)', fontsize=10, fontweight='bold')
    axes[0].set_ylim(-4.2, 4.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        'Hiệu quả thay Convolutional Stem theo quy mô dữ liệu (từ bảng validation đã xác minh của Hiền)',
        fontsize=11.5, fontweight='bold', y=1.04,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_stem.with_suffix('.png'), dpi=180, bbox_inches='tight')
    fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_stem_comparison_diagram(
    out_stem: Path = OUT_DIR / 'vit_vs_vit_conv_stem_diagram',
) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis('off')

    def box(x, y, w, h, title, sub, fc, ec='#2c3e50'):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.12',
            facecolor=fc, edgecolor=ec, linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.64, title, ha='center', va='center', fontsize=9.2, fontweight='bold', color='#111111')
        ax.text(x + w / 2, y + h * 0.28, sub, ha='center', va='center', fontsize=8.0, color='#333333')

    def arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#34495e', lw=1.6))

    ax.text(6.0, 4.9, 'So sánh cấu trúc đầu vào: ViT gốc (PatchEmbedding) vs ViT-Conv (ConvStem 4 tầng)',
            ha='center', va='center', fontsize=12, fontweight='bold', color='#173752')

    # Input image
    box(0.2, 1.95, 1.35, 1.25, 'Ảnh vào', 'RGB 3×32×32\nCIFAR-10 / 100', '#eef4fa', '#173752')

    # Top branch: ViT original
    ax.text(4.0, 4.35, 'Nhánh 1: ViT gốc (PatchEmbedding không chồng lấp — 4.704 params)',
            ha='center', va='center', fontsize=9.2, fontweight='bold', color='#1f77b4')
    box(2.0, 3.25, 4.1, 0.92, 'PatchEmbedding: Conv2d(3→96, k=4, s=4)',
        'Ô 4×4 rời rạc · [B, 96, 8, 8] → [B, 64, 96]', '#dceeff', '#1f77b4')

    # Bottom branch: ViT-Conv (căn giữa trên dãy 4 khối đỏ 1.95..7.49 để không chạm hộp Ảnh vào)
    ax.text(4.72, 2.30, 'Nhánh 2: ViT-Conv (ConvStem chồng lấp RF 7×7 — 10.640 params, +5.936)',
            ha='center', va='center', fontsize=9.0, fontweight='bold', color='#c0392b')
    box(1.95, 0.72, 1.25, 1.25, 'Conv 3×3\ns=2, p=1', '3→16\nBN+GELU\n16×16 (464)', '#fdecea', '#c0392b')
    box(3.38, 0.72, 1.25, 1.25, 'Conv 3×3\ns=1, p=1', '16→16\nBN+GELU\n16×16 (2.336)', '#fdecea', '#c0392b')
    box(4.81, 0.72, 1.25, 1.25, 'Conv 3×3\ns=2, p=1', '16→32\nBN+GELU\n8×8 (4.672)', '#fdecea', '#c0392b')
    box(6.24, 0.72, 1.25, 1.25, 'Conv 1×1\ns=1, bias', '32→96\nChiếu tuyến tính\n8×8 (3.168)', '#fadbd8', '#c0392b')

    # Shared trunk
    box(7.95, 1.75, 1.85, 1.65, 'Chuỗi Token\n+ CLS + PosEmbed',
        'Giữ nguyên 100%:\n[B, 65, 96]\n4 Pre-LN Encoder\n4 head (d_k=24)', '#eef8ee', '#2e7d32')
    box(10.15, 1.95, 1.65, 1.25, 'LN + Linear Head',
        '10 lớp: 274k / 280k\n100 lớp: 283k / 289k\n(chênh ≤ +2,16%)', '#f5eef8', '#6c3483')

    # Arrows
    arrow(1.55, 2.80, 2.00, 3.65)
    arrow(1.55, 2.30, 1.95, 1.35)
    arrow(3.20, 1.35, 3.38, 1.35)
    arrow(4.63, 1.35, 4.81, 1.35)
    arrow(6.06, 1.35, 6.24, 1.35)
    arrow(6.10, 3.65, 7.95, 2.95)
    arrow(7.49, 1.35, 7.95, 2.25)
    arrow(9.80, 2.57, 10.15, 2.57)

    ax.text(6.0, 0.22,
            'Cùng recipe AdamW (lr=3e-4, wd=0,05, dropout=0,1, 100 ep) · Cùng manifest & 65 token · Khớp ngưỡng tham số ≤ 3%.',
            ha='center', va='center', fontsize=8.6, style='italic', color='#444444')

    fig.tight_layout()
    fig.savefig(out_stem.with_suffix('.png'), dpi=180, bbox_inches='tight')
    fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_attention_by_layer()
    plot_stem_delta_vs_ratio()
    plot_stem_comparison_diagram()
    print('Generated 3 extension figures (PNG + PDF) in', OUT_DIR.as_posix())


if __name__ == '__main__':
    main()
