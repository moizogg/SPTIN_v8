"""Phase 7 unit tests for building roof refinement and overhanging vegetation removal."""

from __future__ import annotations

import numpy as np
import pytest

from sptinvisualizer.config import GeometryConfig
from sptinvisualizer.geometry import refine_building_roofs
from sptinvisualizer.preprocessing import compute_local_pca_features


def _make_roof_scene(*, include_overhang: bool = True, include_tiny_canopy: bool = True):
    rng = np.random.default_rng(101)
    # 1. Flat roof [0..6] x [0..5] at Z=6.0 (area = 30 m^2)
    fx, fy = np.meshgrid(np.linspace(0.0, 6.0, 13), np.linspace(0.0, 5.0, 11))
    flat_roof = np.column_stack([fx.ravel(), fy.ravel(), np.full(fx.size, 6.0)])

    # 2. Sloped gable roof [10..16] x [0..5], Z = 5.0 + 0.35*(x - 10) (area = 30 m^2)
    sx, sy = np.meshgrid(np.linspace(10.0, 16.0, 13), np.linspace(0.0, 5.0, 11))
    sloped_roof = np.column_stack([sx.ravel(), sy.ravel(), 5.0 + 0.35 * (sx.ravel() - 10.0)])

    # 3. Vertical wall attached along X=0 of flat roof, Z=1.5..5.5
    wy, wz = np.meshgrid(np.linspace(0.0, 5.0, 11), np.linspace(1.5, 5.5, 9))
    wall = np.column_stack([np.zeros(wy.size), wy.ravel(), wz.ravel()])

    parts = [flat_roof, sloped_roof, wall]
    n_flat = len(flat_roof)
    n_sloped = len(sloped_roof)
    n_wall = len(wall)

    overhang_slice = slice(0, 0)
    if include_overhang:
        # Scattered tree branches +1.2 m above flat roof [2..4] x [1.5..3.5]
        oh = np.column_stack(
            [
                rng.uniform(2.0, 4.0, 24),
                rng.uniform(1.5, 3.5, 24),
                rng.uniform(6.9, 8.2, 24),
            ]
        )
        start = sum(len(p) for p in parts)
        parts.append(oh)
        overhang_slice = slice(start, start + len(oh))

    tiny_slice = slice(0, 0)
    if include_tiny_canopy:
        # Tiny 2m x 2m planar patch (< 10 m^2) at X=25 -> must be rejected
        tx, ty = np.meshgrid(np.linspace(25.0, 26.5, 5), np.linspace(0.0, 1.5, 5))
        tiny = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, 4.5)])
        start = sum(len(p) for p in parts)
        parts.append(tiny)
        tiny_slice = slice(start, start + len(tiny))

    xyz = np.vstack(parts)
    n = len(xyz)
    hag = xyz[:, 2].astype(np.float32)
    hag_valid = np.ones(n, dtype=np.uint8)
    dales_bldg = np.full(n, 0.85, dtype=np.float32)
    ret_num = np.ones(n, dtype=np.uint8)
    num_ret = np.ones(n, dtype=np.uint8)
    if include_overhang:
        ret_num[overhang_slice] = 1
        num_ret[overhang_slice] = 3
        dales_bldg[overhang_slice] = 0.40

    pca = compute_local_pca_features(xyz, knn=10)
    return xyz, hag, hag_valid, pca, dales_bldg, ret_num, num_ret, n_flat, n_sloped, n_wall, overhang_slice, tiny_slice


@pytest.mark.unit
def test_sloped_and_flat_roof_refinement_and_object_ids() -> None:
    """Flat + sloped roofs and attached walls get refined object IDs; <10 m^2 patch is rejected."""
    xyz, hag, hag_valid, pca, dales_bldg, ret_num, num_ret, n_flat, n_sloped, n_wall, _, tiny_slice = _make_roof_scene()
    res = refine_building_roofs(
        xyz, hag, hag_valid, pca, dales_bldg, ret_num, num_ret, GeometryConfig(), has_valid_returns=True
    )

    assert res.plane_count == 2
    assert np.mean(res.refined_building_mask[:n_flat]) > 0.90
    assert np.mean(res.refined_building_mask[n_flat : n_flat + n_sloped]) > 0.90
    assert np.mean(res.refined_building_mask[n_flat + n_sloped : n_flat + n_sloped + n_wall]) > 0.70
    assert not np.any(res.refined_building_mask[tiny_slice])
    assert int(np.max(res.roof_object_id)) < (1 << 24)


@pytest.mark.unit
@pytest.mark.parametrize("has_valid_returns", [True, False])
def test_overhanging_vegetation_removed_with_and_without_returns(has_valid_returns: bool) -> None:
    """Overhanging canopy above roofs is stripped in both multi-return and zero-return modes."""
    xyz, hag, hag_valid, pca, dales_bldg, ret_num, num_ret, *_ , overhang_slice, _ = _make_roof_scene(
        include_overhang=True, include_tiny_canopy=False
    )
    if not has_valid_returns:
        ret_num[:] = 0
        num_ret[:] = 0

    res = refine_building_roofs(
        xyz,
        hag,
        hag_valid,
        pca,
        dales_bldg,
        ret_num,
        num_ret,
        GeometryConfig(),
        has_valid_returns=has_valid_returns,
    )
    assert np.mean(res.overhang_veg_mask[overhang_slice]) > 0.80
    assert not np.any(res.refined_building_mask[overhang_slice])


@pytest.mark.unit
def test_roof_refinement_respects_unknown_hag_nan() -> None:
    """Unknown HAG (hag_valid=0, NaN) never crashes or silently substitutes HAG=0."""
    xyz, hag, hag_valid, pca, dales_bldg, ret_num, num_ret, n_flat, *_ = _make_roof_scene(
        include_overhang=False, include_tiny_canopy=False
    )
    # Mark half of flat roof as unknown HAG (NaN) with high neural+planar confidence, rest low neural
    hag_valid[:n_flat] = 0
    hag[:n_flat] = np.nan
    dales_bldg[:n_flat] = 0.80

    res = refine_building_roofs(
        xyz, hag, hag_valid, pca, dales_bldg, ret_num, num_ret, GeometryConfig(), has_valid_returns=True
    )
    assert res.plane_count >= 2
    assert np.mean(res.refined_building_mask[:n_flat]) > 0.85


@pytest.mark.unit
def test_lower_wall_attached_down_to_ground_under_roof() -> None:
    """Vertical facade walls under an accepted roof are recovered down to HAG=0.30 m; distant fences stay excluded."""
    rx, ry = np.meshgrid(np.linspace(0.0, 6.0, 13), np.linspace(0.0, 5.0, 11))
    roof = np.column_stack([rx.ravel(), ry.ravel(), np.full(rx.size, 6.0)])

    wy, wz = np.meshgrid(np.linspace(0.0, 5.0, 11), np.linspace(0.4, 5.6, 14))
    wall = np.column_stack([np.zeros(wy.size), wy.ravel(), wz.ravel()])

    fy, fz = np.meshgrid(np.linspace(0.0, 5.0, 11), np.linspace(0.4, 1.8, 5))
    fence = np.column_stack([np.full(fy.size, 20.0), fy.ravel(), fz.ravel()])

    xyz = np.vstack([roof, wall, fence])
    n = len(xyz)
    hag = xyz[:, 2].astype(np.float32)
    hag_valid = np.ones(n, dtype=np.uint8)
    dales_bldg = np.full(n, 0.80, dtype=np.float32)
    ones = np.ones(n, dtype=np.uint8)
    pca = compute_local_pca_features(xyz, knn=10)

    res = refine_building_roofs(
        xyz, hag, hag_valid, pca, dales_bldg, ones, ones, GeometryConfig(), has_valid_returns=True
    )
    wall_mask = res.refined_building_mask[len(roof) : len(roof) + len(wall)]
    lower_wall = wall_mask[wall[:, 2] < 2.0]
    fence_mask = res.refined_building_mask[len(roof) + len(wall) :]

    assert len(lower_wall) > 0
    assert np.mean(lower_wall) > 0.85
    assert not np.any(fence_mask)


@pytest.mark.unit
def test_gabled_roof_subfacets_merged_before_area_gate() -> None:
    """Adjacent pitched roof slopes (<10 m^2 each, >=10 m^2 combined) merge into one building object."""
    lx, ly = np.meshgrid(np.linspace(0.0, 1.8, 7), np.linspace(0.0, 2.8, 9))
    left_slope = np.column_stack([lx.ravel(), ly.ravel(), 5.0 + 0.466 * lx.ravel()])

    rx, ry = np.meshgrid(np.linspace(2.1, 3.9, 7), np.linspace(0.0, 2.8, 9))
    right_slope = np.column_stack([rx.ravel(), ry.ravel(), 5.0 + 0.466 * (4.0 - rx.ravel())])

    # Isolated 6 m^2 planar patch (< 10 m^2) far away -> must stay rejected
    ix, iy = np.meshgrid(np.linspace(20.0, 21.8, 7), np.linspace(0.0, 2.8, 9))
    isolated_patch = np.column_stack([ix.ravel(), iy.ravel(), np.full(ix.size, 5.0)])

    xyz = np.vstack([left_slope, right_slope, isolated_patch])
    n = len(xyz)
    hag = xyz[:, 2].astype(np.float32)
    hag_valid = np.ones(n, dtype=np.uint8)
    dales_bldg = np.full(n, 0.85, dtype=np.float32)
    ones = np.ones(n, dtype=np.uint8)
    pca = compute_local_pca_features(xyz, knn=8)

    res = refine_building_roofs(
        xyz, hag, hag_valid, pca, dales_bldg, ones, ones, GeometryConfig(), has_valid_returns=True
    )
    n_gable = len(left_slope) + len(right_slope)
    gable_ids = set(res.roof_object_id[:n_gable].tolist()) - {0}

    assert res.diagnostics["building_count"] == 1
    assert res.plane_count == 2
    assert len(gable_ids) == 1
    assert np.mean(res.refined_building_mask[:n_gable]) > 0.90
    assert not np.any(res.refined_building_mask[n_gable:])


@pytest.mark.unit
def test_rgb_excess_green_strips_zero_return_canopy_and_protects_roofs() -> None:
    """In zero-return RGB mode, Excess Green foliage above roofs is stripped while neutral grey roofs remain intact."""
    rng = np.random.default_rng(303)
    fx, fy = np.meshgrid(np.linspace(0.0, 6.0, 13), np.linspace(0.0, 5.0, 11))
    roof = np.column_stack([fx.ravel(), fy.ravel(), np.full(fx.size, 6.0)])
    foliage = np.column_stack(
        [
            rng.uniform(2.0, 4.0, 24),
            rng.uniform(1.5, 3.5, 24),
            rng.uniform(6.8, 8.0, 24),
        ]
    )
    xyz = np.vstack([roof, foliage])
    n = len(xyz)
    hag = xyz[:, 2].astype(np.float32)
    hag_valid = np.ones(n, dtype=np.uint8)
    dales_bldg = np.full(n, 0.75, dtype=np.float32)
    dales_bldg[len(roof) :] = 0.55
    zeros = np.zeros(n, dtype=np.uint8)
    rgb = np.full((n, 3), [28000, 27000, 26000], dtype=np.uint16)
    rgb[len(roof) :] = [10000, 45000, 10000]  # Strong green leaves
    pca = compute_local_pca_features(xyz, knn=10)

    res = refine_building_roofs(
        xyz,
        hag,
        hag_valid,
        pca,
        dales_bldg,
        zeros,
        zeros,
        GeometryConfig(),
        has_valid_returns=False,
        rgb=rgb,
    )
    assert res.diagnostics["green_veg_points"] == len(foliage)
    assert np.mean(res.refined_building_mask[: len(roof)]) > 0.90
    assert np.mean(res.overhang_veg_mask[len(roof) :]) > 0.80
    assert not np.any(res.refined_building_mask[len(roof) :])
