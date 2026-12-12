"""Phase 7 unit tests for 3D Catenary RANSAC and GeoJSON/DXF vector export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sptinvisualizer.config import GeometryConfig
from sptinvisualizer.geometry import (
    export_catenaries_dxf,
    export_catenaries_geojson,
    extract_catenaries_ransac,
)


def _synth_catenary_wire(
    anchor_xy: tuple[float, float],
    dir_xy: tuple[float, float],
    *,
    a: float,
    s0: float,
    z0: float,
    s_vals: np.ndarray,
) -> np.ndarray:
    ax, ay = anchor_xy
    ux, uy = dir_xy
    x = ax + s_vals * ux
    y = ay + s_vals * uy
    z = z0 + a * np.cosh((s_vals - s0) / a)
    return np.column_stack([x, y, z])


@pytest.mark.unit
def test_single_and_parallel_catenary_recovery_across_dropouts() -> None:
    """Extract 3 parallel phase conductors + 1 elevated guard wire despite 6 m dropout gaps."""
    rng = np.random.default_rng(7)
    s_all = np.linspace(0.0, 60.0, 45)
    # Punch a 6m dropout gap in [24, 30] and [42, 48]
    s_gapped = s_all[~(((s_all >= 24.0) & (s_all <= 30.0)) | ((s_all >= 42.0) & (s_all <= 48.0)))]

    dir_xy = (float(np.cos(np.deg2rad(25.0))), float(np.sin(np.deg2rad(25.0))))
    perp = (-dir_xy[1], dir_xy[0])

    # 3 parallel phase conductors (offsets -2m, 0m, +2m) + 1 higher guard wire (+2.5 m higher)
    wires_pts = []
    for lat, z_base in [(-2.0, 10.0), (0.0, 10.0), (2.0, 10.0), (0.0, 12.8)]:
        anchor = (10.0 + lat * perp[0], 20.0 + lat * perp[1])
        a = 180.0
        pts = _synth_catenary_wire(anchor, dir_xy, a=a, s0=30.0, z0=z_base - a, s_vals=s_gapped)
        pts += rng.normal(0.0, 0.03, size=pts.shape)
        wires_pts.append(pts)

    cand_xyz = np.vstack(wires_pts)
    cfg = GeometryConfig(catenary_delta_m=0.55, catenary_min_inliers=7)
    extracted = extract_catenaries_ransac(cand_xyz, cfg, max_iters_per_wire=220, seed=42)

    assert len(extracted) == 4
    for w in extracted:
        assert abs(w.plane_normal_z) <= cfg.catenary_max_nz
        assert w.rmse_m < 0.15
        assert w.span_length_m > 45.0
        assert len(w.inlier_indices) >= len(s_gapped) - 2


@pytest.mark.unit
def test_invalid_spans_rejected() -> None:
    """Upward-curving arches, vertical poles, and random 3D noise produce zero catenaries."""
    rng = np.random.default_rng(12)
    cfg = GeometryConfig(catenary_delta_m=0.55, catenary_min_inliers=7)

    # 1. Upward arch (inverted parabola, c2 < 0)
    s = np.linspace(0.0, 40.0, 30)
    arch = np.column_stack([s, np.zeros_like(s), 15.0 - 0.02 * (s - 20.0) ** 2])
    assert extract_catenaries_ransac(arch, cfg) == []

    # 2. Pure vertical pole column (horizontal span < min_span_m)
    pole = np.column_stack([np.zeros(25), np.zeros(25), np.linspace(1.0, 12.0, 25)])
    assert extract_catenaries_ransac(pole, cfg) == []

    # 3. Sparse random 3D noise cloud
    noise = rng.uniform([0.0, 0.0, 5.0], [50.0, 50.0, 25.0], size=(60, 3))
    assert extract_catenaries_ransac(noise, cfg) == []


@pytest.mark.unit
def test_catenary_vector_export_geojson_and_dxf(tmp_path: Path) -> None:
    """Exported GeoJSON and DXF files contain valid 3D catenary geometries."""
    s = np.linspace(0.0, 50.0, 25)
    pts = _synth_catenary_wire((0.0, 0.0), (1.0, 0.0), a=150.0, s0=25.0, z0=12.0 - 150.0, s_vals=s)
    wires = extract_catenaries_ransac(pts, GeometryConfig())
    assert len(wires) == 1

    geojson_path = export_catenaries_geojson(wires, tmp_path / "wires.geojson")
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 1
    assert gj["features"][0]["geometry"]["type"] == "LineString"
    assert len(gj["features"][0]["geometry"]["coordinates"][0]) == 3

    dxf_path = export_catenaries_dxf(wires, tmp_path / "wires.dxf")
    dxf_txt = dxf_path.read_text(encoding="ascii")
    assert "POLYLINE" in dxf_txt and "VERTEX" in dxf_txt and dxf_txt.strip().endswith("EOF")
