# Người đóng góp: Lan Anh (kiểm thử đơn vị cho 3 chỉ số định lượng attention RQ2).
"""Unit tests for patch-to-patch attention metrics in scripts/attention_rq2.py."""

import math

import pytest
import torch

from scripts.attention_rq2 import (
    build_patch_geometry,
    compute_patch_attention_stats,
    uniform_attention_baseline,
)


def test_uniform_attention_matches_analytical_baseline():
    dist_grid, local_mask = build_patch_geometry(8, 8, chebyshev_radius=1)
    baseline = uniform_attention_baseline(8, 8, patch_size=4, chebyshev_radius=1)

    # Known exact local mask counts on 8x8 grid with Chebyshev radius 1:
    # 4 corners * 4 + 24 edges * 6 + 36 interior * 9 = 16 + 144 + 324 = 484
    assert int(local_mask.sum().item()) == 484
    assert baseline['include_diag']['local_ratio'] == pytest.approx(484 / 4096, abs=1e-9)
    assert baseline['exclude_diag']['local_ratio'] == pytest.approx(420 / (64 * 63), abs=1e-9)
    assert baseline['include_diag']['entropy_nats'] == pytest.approx(math.log(64), abs=1e-9)
    assert baseline['exclude_diag']['entropy_nats'] == pytest.approx(math.log(63), abs=1e-9)

    # Construct attention tensor [B=2, H=4, 65, 65] where CLS gets 0.2 and 64 patches share 0.8 uniformly
    attn = torch.zeros(2, 4, 65, 65, dtype=torch.float32)
    attn[:, :, :, 0] = 0.2
    attn[:, :, :, 1:] = 0.8 / 64.0

    for diag_mode, include_diag in (('include_diag', True), ('exclude_diag', False)):
        stats = compute_patch_attention_stats(attn, dist_grid, local_mask, include_diag=include_diag)
        mean_dist = (stats['distance_sum'] / 2.0).mean().item()
        mean_ent = (stats['entropy_nats_sum'] / 2.0).mean().item()
        mean_ent_norm = (stats['entropy_norm_sum'] / 2.0).mean().item()
        mean_local = (stats['local_ratio_sum'] / 2.0).mean().item()
        mean_cls = (stats['cls_mass_sum'] / 2.0).mean().item()

        ref = baseline[diag_mode]
        assert mean_dist == pytest.approx(ref['mean_distance_patches'], abs=1e-5)
        assert mean_ent == pytest.approx(ref['entropy_nats'], abs=1e-5)
        assert mean_ent_norm == pytest.approx(1.0, abs=1e-5)
        assert mean_local == pytest.approx(ref['local_ratio'], abs=1e-5)
        assert mean_cls == pytest.approx(0.2, abs=1e-5)


def test_identity_attention_gives_zero_distance_and_entropy_when_include_diag():
    dist_grid, local_mask = build_patch_geometry(8, 8, chebyshev_radius=1)
    # Every patch attends 100% to itself -> distance=0, entropy=0, local_ratio=1, self_diag=1
    attn = torch.zeros(1, 4, 65, 65, dtype=torch.float32)
    attn[:, :, 0, 0] = 1.0
    for i in range(64):
        attn[:, :, 1 + i, 1 + i] = 1.0

    stats = compute_patch_attention_stats(attn, dist_grid, local_mask, include_diag=True)
    assert stats['distance_sum'].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert stats['entropy_nats_sum'].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert stats['local_ratio_sum'].mean().item() == pytest.approx(1.0, abs=1e-6)
    assert stats['self_diag_sum'].mean().item() == pytest.approx(1.0, abs=1e-6)
