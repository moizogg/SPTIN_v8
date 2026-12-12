"""Leakage-free spatial blocking and CloudCompare 1-tile pilot annotation export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class SpatialBlockSplit:
    """Spatially disjoint Train / Validation / Test masks separated by >= buffer_m."""

    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    buffer_mask: np.ndarray
    block_size_m: float
    buffer_m: float


def create_spatial_block_split(
    xy: np.ndarray,
    *,
    block_size_m: float = 60.0,
    buffer_m: float = 20.0,
) -> SpatialBlockSplit:
    """Partition XY points into Train/Val/Test blocks separated by >= buffer_m exclusion strips."""
    if block_size_m <= 0 or buffer_m <= 0:
        raise ValueError("block_size_m and buffer_m must be positive.")

    n = len(xy)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return SpatialBlockSplit(empty, empty.copy(), empty.copy(), empty.copy(), block_size_m, buffer_m)

    x = np.asarray(xy[:, 0], dtype=np.float64)
    y = np.asarray(xy[:, 1], dtype=np.float64)
    x0, y0 = float(np.min(x)), float(np.min(y))

    period = float(block_size_m + buffer_m)
    rx = np.mod(x - x0, period)
    ry = np.mod(y - y0, period)

    in_block = (rx < block_size_m) & (ry < block_size_m)
    buffer_mask = ~in_block

    bx = np.floor((x - x0) / period).astype(np.int64)
    by = np.floor((y - y0) / period).astype(np.int64)
    block_code = (bx + 2 * by) % 4

    train_mask = in_block & ((block_code == 0) | (block_code == 1))
    val_mask = in_block & (block_code == 2)
    test_mask = in_block & (block_code == 3)

    # Verify strict Euclidean separation >= buffer_m across every pair of active splits
    active_splits = [m for m in (train_mask, val_mask, test_mask) if np.any(m)]
    for i in range(len(active_splits)):
        tree_i = cKDTree(xy[active_splits[i], :2])
        for j in range(i + 1, len(active_splits)):
            dists, _ = tree_i.query(xy[active_splits[j], :2])
            if float(np.min(dists)) < buffer_m - 1e-6:
                raise AssertionError(
                    f"Spatial split leakage detected: min cross-split dist {np.min(dists):.3f} < {buffer_m}"
                )

    return SpatialBlockSplit(
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        buffer_mask=buffer_mask,
        block_size_m=float(block_size_m),
        buffer_m=float(buffer_m),
    )


def export_pilot_tile_for_cloudcompare(
    src_las: str | Path,
    out_tile_las: str | Path,
    *,
    tile_size_m: float = 100.0,
    origin_xy: tuple[float, float] | None = None,
) -> Path:
    """Export a read-only representative 100m x 100m pilot tile for CloudCompare annotation."""
    src_p = Path(src_las).resolve()
    out_p = Path(out_tile_las).resolve()
    if src_p == out_p:
        raise ValueError("Refusing to overwrite original source LAS file.")

    las = laspy.read(src_p)
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    if origin_xy is None:
        cx = 0.5 * (float(np.min(x)) + float(np.max(x))) - 0.5 * tile_size_m
        cy = 0.5 * (float(np.min(y)) + float(np.max(y))) - 0.5 * tile_size_m
    else:
        cx, cy = float(origin_xy[0]), float(origin_xy[1])

    mask = (x >= cx) & (x <= cx + tile_size_m) & (y >= cy) & (y <= cy + tile_size_m)
    if not np.any(mask):
        raise ValueError("Selected pilot tile bounds contain zero points.")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_las = laspy.LasData(las.header)
    out_las.points = las.points[mask].copy()
    out_las.update_header()
    out_las.write(out_p)
    return out_p
