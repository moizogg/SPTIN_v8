"""Disjoint-core halo tiling planner preserving exact original LAS indices."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class TileSpec:
    """Spatial tile with halo context indices and disjoint core-mask."""

    tile_id: str
    row: int
    col: int
    core_bounds: tuple[float, float, float, float]
    halo_bounds: tuple[float, float, float, float]
    halo_indices: np.ndarray
    core_mask: np.ndarray


def plan_halo_tiles(
    xy: np.ndarray,
    tile_size_m: float = 100.0,
    halo_m: float = 15.0,
) -> list[TileSpec]:
    """Partition XY coordinates into disjoint core cells with overlapping halo neighborhoods."""
    if tile_size_m <= 0:
        raise ValueError(f"tile_size_m must be > 0, got {tile_size_m}")
    if halo_m < 0:
        raise ValueError(f"halo_m must be >= 0, got {halo_m}")

    n = len(xy)
    if n == 0:
        return []

    x = np.asarray(xy[:, 0], dtype=np.float64)
    y = np.asarray(xy[:, 1], dtype=np.float64)
    xmin, ymin = float(np.min(x)), float(np.min(y))
    xmax, ymax = float(np.max(x)), float(np.max(y))

    nx = max(1, int(math.ceil((xmax - xmin) / tile_size_m)) if xmax > xmin else 1)
    ny = max(1, int(math.ceil((ymax - ymin) / tile_size_m)) if ymax > ymin else 1)

    tiles: list[TileSpec] = []
    assigned_core_count = 0

    for row in range(ny):
        cy0 = ymin + row * tile_size_m
        cy1 = ymin + (row + 1) * tile_size_m
        in_y = (y >= cy0) & ((y <= cy1) if row == ny - 1 else (y < cy1))

        for col in range(nx):
            cx0 = xmin + col * tile_size_m
            cx1 = xmin + (col + 1) * tile_size_m
            in_x = (x >= cx0) & ((x <= cx1) if col == nx - 1 else (x < cx1))

            in_core_global = in_x & in_y
            if not np.any(in_core_global):
                continue

            hx0, hy0 = cx0 - halo_m, cy0 - halo_m
            hx1, hy1 = cx1 + halo_m, cy1 + halo_m
            in_halo_global = (x >= hx0) & (x <= hx1) & (y >= hy0) & (y <= hy1)

            halo_indices = np.flatnonzero(in_halo_global).astype(np.int64)
            core_mask = in_core_global[halo_indices]
            assigned_core_count += int(np.sum(core_mask))

            tiles.append(
                TileSpec(
                    tile_id=f"r{row:02d}_c{col:02d}",
                    row=row,
                    col=col,
                    core_bounds=(cx0, cy0, cx1, cy1),
                    halo_bounds=(hx0, hy0, hx1, hy1),
                    halo_indices=halo_indices,
                    core_mask=core_mask,
                )
            )

    if assigned_core_count != n:
        raise RuntimeError(
            f"Halo tile planner core count mismatch: assigned {assigned_core_count} != {n}"
        )
    return tiles
