"""Vẽ các sơ đồ kiến trúc và biểu đồ thực nghiệm cho báo cáo và slide từ dữ liệu CSV đã kiểm chứng."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

ATTENTION_DIR = Path('results/extension/attention')
COST_CSV = Path('results/extension/registry/cost_benchmark.csv')
COST_OUT = Path('results/extension/registry/rq3_cost_comparison')
TRANSLATION_CSV = Path('results/extension/seed_validation/translation_summary.csv')
TRANSLATION_OUT = Path('results/extension/seed_validation/rq3_translation_robustness')


def _load_csv(path: Path) -> list[dict]:
    """Đọc toàn bộ các dòng của tệp CSV dưới dạng danh sách từ điển."""
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _fmt_vn(val: float, decimals: int = 2, signed: bool = False) -> str:
    """Định dạng chuỗi số thực dùng dấu phẩy thập phân để gắn nhãn lên biểu đồ."""
    fmt = f'{val:+.{decimals}f}' if signed else f'{val:.{decimals}f}'
    return fmt.replace('.', ',')


def plot_vit_architecture(out_dir: Path = Path('reports/figures')) -> None:
    """Vẽ sơ đồ khối kiến trúc Vision Transformer tự cài (274.282 tham số) và biến thể bỏ E_pos."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.2, 4.5), facecolor='white')
    ax.set_facecolor('white')
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 5.2)
    ax.axis('off')

    def draw_box(x, y, w, h, title, subtitle='', facecolor='#FFFFFF', edgecolor='#334155', lw=1.4):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle='round,pad=0.04,rounding_size=0.08',
            facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.68, title, ha='center', va='center',
                    fontsize=10.5, fontweight='bold', color='#0F172A')
            ax.text(x + w / 2, y + h * 0.30, subtitle, ha='center', va='center',
                    fontsize=8.8, color='#334155', linespacing=1.35)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha='center', va='center',
                    fontsize=10.5, fontweight='bold', color='#0F172A')

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            '', xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle='->', color='#334155', lw=1.6, shrinkA=2, shrinkB=2),
        )

    draw_box(0.20, 2.55, 2.25, 1.75, 'Ảnh CIFAR-10', 'RGB [B, 3, 32, 32]\nLưới 8×8 patch 4×4')
    draw_arrow(2.52, 3.42, 2.98, 3.42)

    draw_box(3.05, 2.55, 2.65, 1.75, 'Patch Embedding', 'Conv2d(3→96, k=4, s=4)\nChuỗi [B, 64, 96]')
    draw_arrow(5.77, 3.42, 6.23, 3.42)

    draw_box(6.30, 2.55, 3.15, 1.75, 'Ghép CLS + PosEmbed',
             'CLS [1,1,96] + E_pos [1,65,96]\nTensor [B, 65, 96] (Ablation: 0)')
    draw_arrow(9.52, 3.42, 9.98, 3.42)

    draw_box(10.05, 2.55, 2.65, 1.75, 'Encoder × 4',
             'Pre-LN · 4 Heads (d_k=24)\nMLP 96→144→96 (GELU)',
             facecolor='#F1F5F9', edgecolor='#0F172A', lw=1.8)
    draw_arrow(12.77, 3.42, 13.23, 3.42)

    draw_box(13.30, 2.55, 1.70, 1.75, 'CLS Head', 'LayerNorm\nLinear → [B, 10]')

    draw_box(0.50, 0.35, 9.20, 1.55,
             'Chi tiết 1 khối Pre-LN Transformer Block (lặp L = 4 lần, tổng 262.080 tham số)',
             "z'_l = z_{l-1} + MHSA(LN(z_{l-1}))    →    z_l = z'_l + MLP(LN(z'_l))    |    Dropout = 0.1",
             facecolor='#F8FAFC', edgecolor='#64748B', lw=1.2)

    draw_box(10.25, 0.35, 4.65, 1.55, 'Trích xuất Attention',
             'get_attention_weights()\n4 tầng × [B, 4, 65, 65] (CLS → 64 patch)',
             facecolor='#F8FAFC', edgecolor='#64748B', lw=1.2)
    draw_arrow(11.38, 2.48, 12.10, 1.98)

    ax.text(7.6, 4.82,
            'Vision Transformer tự cài (274.282 tham số; Ablation bỏ E_pos: 268.042 tham số)',
            ha='center', va='center', fontsize=12.0, fontweight='bold', color='#0F172A')

    fig.tight_layout(pad=0.15)
    fig.savefig(out_dir / 'vit_architecture.pdf', facecolor='white', bbox_inches='tight')
    fig.savefig(out_dir / 'vit_architecture.png', dpi=240, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def plot_attention_by_layer(
    summary_csv: Path = ATTENTION_DIR / 'summary_by_layer.csv',
    meta_json: Path = ATTENTION_DIR / 'attention_rq2_summary.json',
    out_stem: Path = ATTENTION_DIR / 'attention_by_layer_3seed',
) -> None:
    """Vẽ 3 chỉ số patch-to-patch attention theo tầng qua 3 seed trên CIFAR-10 và CIFAR-100."""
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
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=180, bbox_inches='tight')
    fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_stem_delta_vs_ratio(
    rq1_csv: Path = Path('results/extension/seed_validation/rq1_effects.csv'),
    out_stem: Path = ATTENTION_DIR / 'stem_delta_vs_ratio',
) -> None:
    """Vẽ hiệu số Δ = Accuracy(ViT-Conv) − Accuracy(ViT) và chỉ số tương tác I theo tỷ lệ dữ liệu."""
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
            y_text = m + sd + 0.36 if m >= 0 else m - sd - 0.42
            if ds_key == 'cifar10' and xi == 0:
                y_text = m + sd + 0.36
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
        'Hiệu quả thay Convolutional Stem theo quy mô dữ liệu',
        fontsize=11.5, fontweight='bold', y=1.04,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=180, bbox_inches='tight')
    fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_stem_comparison_diagram(
    out_stem: Path = ATTENTION_DIR / 'vit_vs_vit_conv_stem_diagram',
) -> None:
    """Vẽ sơ đồ đối chiếu nhánh PatchEmbedding rời rạc của ViT và nhánh ConvStem chồng lấp RF 11x11."""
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

    box(0.2, 1.95, 1.35, 1.25, 'Ảnh vào', 'RGB 3×32×32\nCIFAR-10 / 100', '#eef4fa', '#173752')

    ax.text(4.0, 4.35, 'Nhánh 1: ViT gốc (PatchEmbedding không chồng lấp — 4.704 params)',
            ha='center', va='center', fontsize=9.2, fontweight='bold', color='#1f77b4')
    box(2.0, 3.25, 4.1, 0.92, 'PatchEmbedding: Conv2d(3→96, k=4, s=4)',
        'Ô 4×4 rời rạc · [B, 96, 8, 8] → [B, 64, 96]', '#dceeff', '#1f77b4')

    ax.text(4.72, 2.30, 'Nhánh 2: ViT-Conv (ConvStem chồng lấp RF 11×11 — 10.640 params, +5.936)',
            ha='center', va='center', fontsize=9.0, fontweight='bold', color='#c0392b')
    box(1.95, 0.72, 1.25, 1.25, 'Conv 3×3\ns=2, p=1', '3→16\nBN+GELU\n16×16 (464)', '#fdecea', '#c0392b')
    box(3.38, 0.72, 1.25, 1.25, 'Conv 3×3\ns=1, p=1', '16→16\nBN+GELU\n16×16 (2.336)', '#fdecea', '#c0392b')
    box(4.81, 0.72, 1.25, 1.25, 'Conv 3×3\ns=2, p=1', '16→32\nBN+GELU\n8×8 (4.672)', '#fdecea', '#c0392b')
    box(6.24, 0.72, 1.25, 1.25, 'Conv 1×1\ns=1, bias', '32→96\nChiếu tuyến tính\n8×8 (3.168)', '#fadbd8', '#c0392b')

    box(7.95, 1.75, 1.85, 1.65, 'Chuỗi Token\n+ CLS + PosEmbed',
        'Giữ nguyên 100%:\n[B, 65, 96]\n4 Pre-LN Encoder\n4 head (d_k=24)', '#eef8ee', '#2e7d32')
    box(10.15, 1.95, 1.65, 1.25, 'LN + Linear Head',
        '10 lớp: 274k / 280k\n100 lớp: 283k / 289k\n(chênh ≤ +2,16%)', '#f5eef8', '#6c3483')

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
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=180, bbox_inches='tight')
    fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_rq3_cost(csv_path: Path = COST_CSV, out_stem: Path = COST_OUT) -> None:
    """Vẽ biểu đồ 4 khung so sánh chi phí tính toán RQ3 giữa ResNet, ViT và ViT-Conv."""
    rows = _load_csv(csv_path)
    data = {
        (r['dataset'], r['architecture'], r['mode'], int(r['batch_size'])): r
        for r in rows
    }

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4), facecolor='white')
    for ax in axes.flat:
        ax.set_facecolor('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#475569')
        ax.spines['bottom'].set_color('#475569')
        ax.grid(True, axis='y', linestyle='--', linewidth=0.7, color='#CBD5E1', alpha=0.8)
        ax.set_axisbelow(True)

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

    _draw_grouped(axes[0, 1], 'infer', 128, 'latency_ms_mean',
                  '(b) Độ trễ suy luận (B = 128, ms/lô)', 'Thời gian (ms / lô)', 2.85, 2)
    _draw_grouped(axes[1, 0], 'train_step', 128, 'latency_ms_mean',
                  '(c) Thời gian 1 bước huấn luyện (B = 128, ms/bước)', 'Thời gian (ms / bước)', 12.2, 2)
    _draw_grouped(axes[1, 1], 'train_step', 128, 'peak_memory_allocated_mb',
                  '(d) Bộ nhớ GPU đỉnh khi huấn luyện (B = 128, MiB)', 'Bộ nhớ cấp phát đỉnh (MiB)', 385.0, 1)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(
        'Chi phí thực đo trên GPU CUDA (FP32, 300 vòng đồng bộ sau 50 vòng làm nóng)',
        fontsize=11.8, fontweight='bold', color='#0F172A', y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925])

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=240, facecolor='white', bbox_inches='tight')
    fig.savefig(out_stem.with_suffix('.pdf'), facecolor='white', bbox_inches='tight')
    plt.close(fig)


def plot_rq3_translation(csv_path: Path = TRANSLATION_CSV, out_stem: Path = TRANSLATION_OUT) -> None:
    """Vẽ biểu đồ đối chiếu mức giảm accuracy và tỷ lệ giữ nhãn khi dịch ảnh 1, 2, 4 pixel."""
    rows = _load_csv(csv_path)
    data = {
        (r['dataset'], r['ratio'], int(r['pixels']), r['metric']): (float(r['mean']), float(r['sample_sd']))
        for r in rows
    }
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
        ax_top = axes[0, col_idx]
        ax_top.axhline(0.0, color='#64748B', linewidth=0.9)
        for ratio, metric, lbl, color, ls, marker, dx in series_drop:
            ys = [data[(ds_key, ratio, int(p), metric)][0] for p in px]
            sds = [data[(ds_key, ratio, int(p), metric)][1] for p in px]
            ax_top.errorbar(
                px + dx, ys, yerr=sds, label=lbl, color=color, linestyle=ls,
                marker=marker, markersize=5.5, linewidth=1.9, capsize=3, zorder=3,
            )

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
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, 0.955))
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
    """Sinh các biểu đồ kiến trúc, attention, chi phí và độ bền dịch ảnh theo lựa chọn --figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--figure',
        choices=('all', 'vit-arch', 'extension', 'cost', 'translation'),
        default='all',
    )
    args = parser.parse_args()

    if args.figure in ('all', 'vit-arch'):
        plot_vit_architecture()
    if args.figure in ('all', 'extension'):
        plot_attention_by_layer()
        plot_stem_delta_vs_ratio()
        plot_stem_comparison_diagram()
    if args.figure in ('all', 'cost'):
        plot_rq3_cost()
    if args.figure in ('all', 'translation'):
        plot_rq3_translation()


if __name__ == '__main__':
    main()
