"""Cached IDW DTM generation and 5-check robust HAG validity (hag_valid)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import rasterio
from scipy.spatial import cKDTree

from sptinvisualizer.config.schema import PreprocessingConfig
from sptinvisualizer.preprocessing.anomaly import (
    build_pdal_array,
    run_pdal_stages,
    scatter_by_gpstime,
)

HAG_INVALID_UNKNOWN = 0
HAG_VALID_DELAUNAY = 1
HAG_VALID_NEAREST_FALLBACK = 2


@dataclass
class HagResult:
    """Height-Above-Ground arrays and 5-check validity diagnostics."""

    hag: np.ndarray
    hag_valid: np.ndarray
    nearest_ground_dist: np.ndarray
    dtm_path: Path | None
    dtm_z: np.ndarray
    diagnostics: dict[str, Any]


def build_cached_dtm(
    xyz: np.ndarray,
    ground_mask: np.ndarray,
    dtm_path: str | Path,
    resolution_m: float = 0.75,
    nodata: float = -9999.0,
    radius_m: float | None = None,
) -> Path:
    """Generate an IDW GeoTIFF DTM from ground points and write atomically."""
    out_path = Path(dtm_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    g_idx = np.flatnonzero(ground_mask)
    if len(g_idx) < 3:
        raise ValueError(f"Cannot build DTM with fewer than 3 ground points (got {len(g_idx)}).")

    g_arr = build_pdal_array(xyz[g_idx], g_idx, classification=np.full(len(g_idx), 2, dtype=np.uint8))
    effective_radius = float(radius_m) if radius_m is not None else float(max(3.0 * float(resolution_m), 2.5))

    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=".tmp_dtm_", suffix=".tif")
    os.close(fd)
    try:
        run_pdal_stages(
            [
                {
                    "type": "writers.gdal",
                    "filename": tmp_name,
                    "gdaldriver": "GTiff",
                    "output_type": "idw",
                    "resolution": float(resolution_m),
                    "radius": effective_radius,
                    "nodata": float(nodata),
                }
            ],
            g_arr,
        )
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path


def sample_dtm_raster(dtm_path: str | Path, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample a cached GeoTIFF DTM at (N, 2) XY locations via vectorized affine lookup."""
    n = len(xy)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)

    with rasterio.open(Path(dtm_path)) as ds:
        bounds = ds.bounds
        band = ds.read(1)
        inv_t = ~ds.transform
        nodata = ds.nodata
        h, w = band.shape

    x = xy[:, 0].astype(np.float64)
    y = xy[:, 1].astype(np.float64)
    in_bounds = (
        (x >= bounds.left)
        & (x <= bounds.right)
        & (y >= bounds.bottom)
        & (y <= bounds.top)
    )
    cols_f = inv_t.a * x + inv_t.b * y + inv_t.c
    rows_f = inv_t.d * x + inv_t.e * y + inv_t.f
    cols = np.floor(cols_f).astype(np.int64)
    rows = np.floor(rows_f).astype(np.int64)
    idx_ok = in_bounds & (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)

    sampled = np.full(n, np.nan, dtype=np.float64)
    if np.any(idx_ok):
        sampled[idx_ok] = band[rows[idx_ok], cols[idx_ok]].astype(np.float64)

    valid = idx_ok & np.isfinite(sampled)
    if nodata is not None:
        valid &= np.abs(sampled - float(nodata)) > 1e-6

    dtm_z = np.where(valid, sampled, np.nan).astype(np.float32)
    return dtm_z, valid


def _detect_degenerate_neighbors(
    nbr_xy: np.ndarray,
    collinear_area_eps: float,
    duplicate_xy_eps_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check (N, k, 2) local ground neighbor sets for collinearity and duplicate XY pairs."""
    n, k, _ = nbr_xy.shape
    if k < 3:
        all_true = np.ones(n, dtype=bool)
        return all_true, all_true, all_true

    # 1. Duplicate XY detection: check pairwise distance among neighbor coordinates
    diffs = nbr_xy[:, :, None, :] - nbr_xy[:, None, :, :]
    sq_dists = np.sum(diffs * diffs, axis=-1)
    eye = np.eye(k, dtype=bool)[None, :, :]
    sq_dists_off = np.where(eye, np.inf, sq_dists)
    has_dup_xy = np.min(sq_dists_off, axis=(1, 2)) < (duplicate_xy_eps_m**2)

    # Check if fewer than 3 distinct quantized XY coordinates exist
    q_xy = np.rint(nbr_xy / max(duplicate_xy_eps_m, 1e-9)).astype(np.int64)
    unique_lt_3 = np.zeros(n, dtype=bool)
    for i in range(n):
        if has_dup_xy[i]:
            if len(np.unique(q_xy[i], axis=0)) < 3:
                unique_lt_3[i] = True

    # 2. Vectorized 2x2 covariance collinearity check
    centered = nbr_xy - np.mean(nbr_xy, axis=1, keepdims=True)
    cxx = np.mean(centered[:, :, 0] ** 2, axis=1)
    cyy = np.mean(centered[:, :, 1] ** 2, axis=1)
    cxy = np.mean(centered[:, :, 0] * centered[:, :, 1], axis=1)
    trace = cxx + cyy
    disc = np.sqrt(np.maximum(0.0, (cxx - cyy) ** 2 + 4.0 * (cxy**2)))
    lam_max = 0.5 * (trace + disc)
    lam_min = 0.5 * (trace - disc)

    is_collinear = (lam_min < collinear_area_eps) | (
        lam_min < 1e-6 * np.maximum(lam_max, 1e-12)
    )
    return unique_lt_3, has_dup_xy, is_collinear


def _points_in_local_hull(xy: np.ndarray, nbr_xy: np.ndarray, nearest_dist: np.ndarray, eps: float) -> np.ndarray:
    """Return True if each query xy[i] lies inside/on the 2D convex hull of nbr_xy[i]."""
    n, k, _ = nbr_xy.shape
    enclosed = np.zeros(n, dtype=bool)
    on_vertex = nearest_dist <= eps
    enclosed[on_vertex] = True

    rem = np.flatnonzero(~on_vertex)
    if len(rem) == 0 or k < 3:
        return enclosed

    dx = nbr_xy[rem, :, 0] - xy[rem, 0:1]
    dy = nbr_xy[rem, :, 1] - xy[rem, 1:2]
    angles = np.sort(np.arctan2(dy, dx), axis=1)
    gaps = np.diff(angles, axis=1)
    wrap_gap = (2.0 * np.pi) + angles[:, 0:1] - angles[:, -1:]
    max_gap = np.maximum(np.max(gaps, axis=1), wrap_gap[:, 0])
    # Inside or on boundary iff no open half-plane misses all neighbors (max angular gap <= pi)
    enclosed[rem] = max_gap <= (np.pi + 1e-6)
    return enclosed


def compute_robust_hag(
    xyz: np.ndarray,
    ground_mask: np.ndarray,
    cfg: PreprocessingConfig,
    dtm_path: str | Path | None = None,
    require_dtm_valid: bool = True,
) -> HagResult:
    """Compute HAG and 5-check hag_valid mask, enforcing HAG=NaN whenever hag_valid==0."""
    n = len(xyz)
    if len(ground_mask) != n:
        raise ValueError(f"Length mismatch: xyz={n}, ground_mask={len(ground_mask)}")

    if n == 0:
        return HagResult(
            hag=np.zeros(0, dtype=np.float32),
            hag_valid=np.zeros(0, dtype=np.uint8),
            nearest_ground_dist=np.zeros(0, dtype=np.float32),
            dtm_path=Path(dtm_path) if dtm_path else None,
            dtm_z=np.zeros(0, dtype=np.float32),
            diagnostics={"total_points": 0},
        )

    n_ground = int(np.sum(ground_mask))
    if n_ground < 3:
        return HagResult(
            hag=np.full(n, np.nan, dtype=np.float32),
            hag_valid=np.zeros(n, dtype=np.uint8),
            nearest_ground_dist=np.full(n, np.inf, dtype=np.float32),
            dtm_path=Path(dtm_path) if dtm_path else None,
            dtm_z=np.full(n, np.nan, dtype=np.float32),
            diagnostics={"total_points": n, "ground_points": n_ground, "reason": "insufficient_ground"},
        )

    orig_idx = np.arange(n, dtype=np.int64)
    cls_arr = np.where(ground_mask, 2, 1).astype(np.uint8)
    pdal_in = build_pdal_array(xyz, orig_idx, classification=cls_arr)

    # 1. PDAL filters.hag_delaunay (allow_extrapolation=False) & cross-check filters.hag_nn
    del_out = run_pdal_stages(
        [
            {
                "type": "filters.hag_delaunay",
                "count": int(cfg.hag_delaunay_count),
                "allow_extrapolation": False,
            }
        ],
        pdal_in.copy(),
    )
    hag_del = scatter_by_gpstime(del_out, "HeightAboveGround", n, np.dtype(np.float64))
    del del_out

    nn_out = run_pdal_stages(
        [{"type": "filters.hag_nn", "count": 1, "allow_extrapolation": True}],
        pdal_in,
    )
    del pdal_in
    hag_nn = scatter_by_gpstime(nn_out, "HeightAboveGround", n, np.dtype(np.float64))
    del nn_out

    # 2. Optional cached IDW DTM check (Check 5)
    resolved_dtm: Path | None = None
    if dtm_path is not None:
        resolved_dtm = Path(dtm_path)
        if not resolved_dtm.is_file():
            build_cached_dtm(
                xyz,
                ground_mask,
                resolved_dtm,
                resolution_m=float(cfg.dtm_resolution_m),
            )
        dtm_z, dtm_valid = sample_dtm_raster(resolved_dtm, xyz[:, :2])
    else:
        dtm_z = np.full(n, np.nan, dtype=np.float32)
        dtm_valid = np.ones(n, dtype=bool)

    # 3. Five-check hag_valid evaluation (chunked to stay within Colab RAM on 8M+ points)
    ground_xy = xyz[ground_mask, :2].astype(np.float64)
    gx_min, gy_min = np.min(ground_xy, axis=0)
    gx_max, gy_max = np.max(ground_xy, axis=0)

    # Check 1: Global ground bounding-box membership
    in_global_bbox = (
        (xyz[:, 0] >= gx_min)
        & (xyz[:, 0] <= gx_max)
        & (xyz[:, 1] >= gy_min)
        & (xyz[:, 1] <= gy_max)
    )

    k_eff = min(int(cfg.hag_delaunay_count), n_ground)
    tree = cKDTree(ground_xy)
    nearest_dist = np.empty(n, dtype=np.float32)
    unique_lt_3 = np.zeros(n, dtype=bool)
    has_dup_xy = np.zeros(n, dtype=bool)
    is_collinear = np.zeros(n, dtype=bool)
    locally_enclosed = np.zeros(n, dtype=bool)

    chunk_size = 200_000
    collinear_eps = float(cfg.collinear_area_eps)
    dup_eps = float(cfg.duplicate_xy_eps_m)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        xy_chunk = xyz[start:end, :2].astype(np.float64)
        dists, nbr_idx = tree.query(xy_chunk, k=k_eff, workers=-1)
        if k_eff == 1:
            dists = dists[:, None]
            nbr_idx = nbr_idx[:, None]
        n_dist_chunk = dists[:, 0].astype(np.float32)
        nearest_dist[start:end] = n_dist_chunk

        nbr_xy = ground_xy[nbr_idx]
        u_lt3, dup_c, col_c = _detect_degenerate_neighbors(
            nbr_xy,
            collinear_area_eps=collinear_eps,
            duplicate_xy_eps_m=dup_eps,
        )
        unique_lt_3[start:end] = u_lt3
        has_dup_xy[start:end] = dup_c
        is_collinear[start:end] = col_c
        locally_enclosed[start:end] = _points_in_local_hull(
            xy_chunk,
            nbr_xy,
            n_dist_chunk,
            eps=dup_eps,
        )

    # Check 2: Nearest-ground horizontal distance bound
    within_dmax = nearest_dist <= float(cfg.hag_max_nearest_dist_m)

    # Check 3: Degenerate Delaunay triangulation
    pdal_spurious_zero = (
        (~ground_mask)
        & (np.abs(hag_del) < 1e-5)
        & (
            (np.abs(hag_nn) > 0.05)
            | (dtm_valid & np.isfinite(dtm_z) & (np.abs(xyz[:, 2] - dtm_z) > 0.05))
        )
    )
    is_degenerate = unique_lt_3 | is_collinear | (has_dup_xy & pdal_spurious_zero) | pdal_spurious_zero

    # Check 5: DTM nodata check
    dtm_ok = dtm_valid if (resolved_dtm is not None and require_dtm_valid) else np.ones(n, dtype=bool)

    eligible = in_global_bbox & within_dmax & (~is_degenerate) & dtm_ok & np.isfinite(hag_del)
    hag_valid = np.zeros(n, dtype=np.uint8)
    hag_valid[eligible & locally_enclosed] = HAG_VALID_DELAUNAY
    hag_valid[eligible & (~locally_enclosed)] = HAG_VALID_NEAREST_FALLBACK

    # Enforce strict unknown=NaN rule whenever hag_valid == 0
    hag = np.where(hag_valid > 0, hag_del, np.nan).astype(np.float32)

    diagnostics: dict[str, Any] = {
        "total_points": n,
        "ground_points": n_ground,
        "valid_delaunay_count": int(np.sum(hag_valid == HAG_VALID_DELAUNAY)),
        "valid_nearest_fallback_count": int(np.sum(hag_valid == HAG_VALID_NEAREST_FALLBACK)),
        "invalid_unknown_count": int(np.sum(hag_valid == HAG_INVALID_UNKNOWN)),
        "outside_global_bbox_count": int(np.sum(~in_global_bbox)),
        "exceeded_dmax_count": int(np.sum(~within_dmax)),
        "degenerate_delaunay_count": int(np.sum(is_degenerate)),
        "dtm_nodata_invalid_count": int(np.sum(~dtm_ok)),
    }

    return HagResult(
        hag=hag,
        hag_valid=hag_valid,
        nearest_ground_dist=nearest_dist,
        dtm_path=resolved_dtm,
        dtm_z=dtm_z,
        diagnostics=diagnostics,
    )
