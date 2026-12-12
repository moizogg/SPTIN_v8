"""Phase 7 unit tests for two-pass support/wire classification and road child evidence."""

from __future__ import annotations

import numpy as np
import pytest

from sptinvisualizer.config import GeometryConfig
from sptinvisualizer.geometry import compute_road_child_evidence, run_two_pass_wire_and_support
from sptinvisualizer.preprocessing import compute_local_pca_features


@pytest.mark.unit
def test_two_pass_tower_utility_light_pole_and_abstention() -> None:
    """Separate Tower (15), Utility Pole (64/2), Light Pole (64/3), Ambiguous (1), and Tree Trunk."""
    rng = np.random.default_rng(55)
    parts: list[np.ndarray] = []
    dales_cls: list[np.ndarray] = []

    def add_part(pts: np.ndarray, cls_idx: int) -> slice:
        start = sum(len(p) for p in parts)
        parts.append(pts)
        dales_cls.append(np.full(len(pts), cls_idx, dtype=np.int64))
        return slice(start, start + len(pts))

    # 1. Tall wide-footprint lattice Transmission Tower at (0, 0), HAG 0.5..20 m, width 4 m, 140 pts
    tx = rng.uniform(-2.0, 2.0, 140)
    ty = rng.uniform(-2.0, 2.0, 140)
    tz = np.linspace(0.5, 20.0, 140)
    tower_sl = add_part(np.column_stack([tx, ty, tz]), 6)

    # 2. Compact Utility Pole 1 at (40, 0), HAG 0.4..12 m, 22 pts
    u1_pts = np.column_stack([np.full(22, 40.0) + rng.normal(0, 0.05, 22), rng.normal(0, 0.05, 22), np.linspace(0.4, 12.0, 22)])
    u1_sl = add_part(u1_pts, 6)

    # 3. Compact Utility Pole 2 at (80, 0), HAG 0.4..12 m, 22 pts
    u2_pts = np.column_stack([np.full(22, 80.0) + rng.normal(0, 0.05, 22), rng.normal(0, 0.05, 22), np.linspace(0.4, 12.0, 22)])
    u2_sl = add_part(u2_pts, 6)

    # 4. Two catenary conductors (0->80m at lat -1,+1) + 1 guard wire (0->80m at +15m)
    s_vals = np.linspace(1.0, 79.0, 40)
    s_gapped = s_vals[~((s_vals >= 28.0) & (s_vals <= 35.0))]
    a_sag = 250.0
    c1 = np.column_stack([s_gapped, np.full_like(s_gapped, -0.8), (11.5 - a_sag) + a_sag * np.cosh((s_gapped - 40.0) / a_sag)])
    c2 = np.column_stack([s_gapped, np.full_like(s_gapped, 0.8), (11.5 - a_sag) + a_sag * np.cosh((s_gapped - 40.0) / a_sag)])
    g1 = np.column_stack([s_gapped, np.zeros_like(s_gapped), (14.5 - a_sag) + a_sag * np.cosh((s_gapped - 40.0) / a_sag)])
    c1_sl = add_part(c1, 4)
    c2_sl = add_part(c2, 4)
    g1_sl = add_part(g1, 4)

    # 5. Light Pole at (20, 35) next to road strip at Y=37, NO wire attachment
    lp_pts = np.column_stack([np.full(18, 20.0) + rng.normal(0, 0.04, 18), np.full(18, 35.0) + rng.normal(0, 0.04, 18), np.linspace(0.3, 9.0, 18)])
    lp_sl = add_part(lp_pts, 6)

    # 6. Ambiguous isolated post at (20, 90) far from road and wires -> must abstain Class 1
    amb_pts = np.column_stack([np.full(16, 20.0) + rng.normal(0, 0.04, 16), np.full(16, 90.0) + rng.normal(0, 0.04, 16), np.linspace(0.3, 8.0, 16)])
    amb_sl = add_part(amb_pts, 6)

    # 7. Tree trunk at (60, 70) with surrounding leafy canopy crown -> must be rejected!
    trunk = np.column_stack([np.full(16, 60.0), np.full(16, 70.0), np.linspace(0.3, 8.0, 16)])
    trunk_sl = add_part(trunk, 1)
    crown_ang = rng.uniform(0, 2 * np.pi, 35)
    crown_r = rng.uniform(1.0, 2.3, 35)
    crown = np.column_stack([60.0 + crown_r * np.cos(crown_ang), 70.0 + crown_r * np.sin(crown_ang), rng.uniform(5.5, 9.0, 35)])
    _ = add_part(crown, 1)

    xyz = np.vstack(parts)
    n = len(xyz)
    dales_probs = np.full((n, 8), 0.02, dtype=np.float32)
    cls_vec = np.concatenate(dales_cls)
    dales_probs[np.arange(n), cls_vec] = 0.86

    hag = xyz[:, 2].astype(np.float32)
    hag_valid = np.ones(n, dtype=np.uint8)
    pca = compute_local_pca_features(xyz, knn=10)

    # Road strip near light pole (Y in [36, 40])
    road_mask = np.zeros(n, dtype=bool)
    road_xy = np.column_stack([np.linspace(15.0, 25.0, 10), np.full(10, 38.0), np.zeros(10)])
    # Append road strip cleanly
    xyz = np.vstack([xyz, road_xy])
    hag = np.concatenate([hag, np.zeros(10, dtype=np.float32)])
    hag_valid = np.concatenate([hag_valid, np.ones(10, dtype=np.uint8)])
    dales_probs = np.vstack([dales_probs, np.tile([0.86, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02], (10, 1)).astype(np.float32)])
    road_mask = np.concatenate([road_mask, np.ones(10, dtype=bool)])
    pca = compute_local_pca_features(xyz, knn=10)

    res = run_two_pass_wire_and_support(
        xyz, hag, hag_valid, pca, dales_probs, GeometryConfig(), road_mask=road_mask
    )

    # Tower -> ASPRS 15, asset_type=1
    assert np.all(res.support_class[tower_sl] == 15)
    assert np.all(res.support_asset_type[tower_sl] == 1)

    # Utility poles -> ASPRS 64, asset_type=2
    assert np.all(res.support_class[u1_sl] == 64)
    assert np.all(res.support_asset_type[u1_sl] == 2)
    assert np.all(res.support_class[u2_sl] == 64)
    assert np.all(res.support_asset_type[u2_sl] == 2)

    # Light pole -> ASPRS 64, asset_type=3
    assert np.all(res.support_class[lp_sl] == 64)
    assert np.all(res.support_asset_type[lp_sl] == 3)

    # Ambiguous isolated post -> abstained Class 1, asset_type=0
    assert np.all(res.support_class[amb_sl] == 1)
    assert np.all(res.support_asset_type[amb_sl] == 0)

    # Tree trunk rejected by canopy-crown filter
    assert np.all(res.support_class[trunk_sl] == 0)

    # Wires: 2 conductors (Class 14) + 1 guard wire (Class 13)
    assert res.diagnostics["extracted_wires"] == 3
    assert res.diagnostics["guard_wires"] == 1
    assert res.diagnostics["conductor_wires"] == 2
    assert np.mean(res.wire_class[c1_sl] == 14) > 0.90
    assert np.mean(res.wire_class[c2_sl] == 14) > 0.90
    assert np.mean(res.wire_class[g1_sl] == 13) > 0.90


@pytest.mark.unit
def test_road_child_evidence_separates_asphalt_from_grass() -> None:
    """Flat neutral-grey asphalt gets high road likelihood; flat green grass & rough terrain stay Ground."""
    # 1. Flat grey asphalt patch [0..10] x [0..10], Z=0
    ax, ay = np.meshgrid(np.linspace(0.0, 10.0, 11), np.linspace(0.0, 10.0, 11))
    asphalt = np.column_stack([ax.ravel(), ay.ravel(), np.zeros(ax.size)])
    # 2. Flat green grass patch [20..30] x [0..10], Z=0
    gx, gy = np.meshgrid(np.linspace(20.0, 30.0, 11), np.linspace(0.0, 10.0, 11))
    grass = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    # 3. Rough tilted terrain patch [40..50] x [0..10]
    rx, ry = np.meshgrid(np.linspace(40.0, 50.0, 11), np.linspace(0.0, 10.0, 11))
    rng = np.random.default_rng(3)
    rough = np.column_stack([rx.ravel(), ry.ravel(), 0.4 * (rx.ravel() - 40.0) + rng.normal(0.0, 0.35, rx.size)])

    xyz = np.vstack([asphalt, grass, rough])
    n = len(xyz)
    terrain_mask = np.ones(n, dtype=bool)
    rgb = np.zeros((n, 3), dtype=np.uint16)
    rgb[: len(asphalt)] = [24000, 24200, 24100]  # Neutral asphalt gray
    rgb[len(asphalt) : len(asphalt) + len(grass)] = [10000, 42000, 12000]  # Green grass
    rgb[len(asphalt) + len(grass) :] = [28000, 21000, 15000]  # Bare soil

    pca = compute_local_pca_features(xyz, knn=12)
    res = compute_road_child_evidence(
        xyz, terrain_mask, pca, intensity=np.full(n, 12000.0), rgb=rgb
    )

    assert np.mean(res.road_mask[: len(asphalt)]) > 0.90
    assert not np.any(res.road_mask[len(asphalt) : len(asphalt) + len(grass)])
    assert np.mean(res.road_mask[len(asphalt) + len(grass) :]) < 0.15
