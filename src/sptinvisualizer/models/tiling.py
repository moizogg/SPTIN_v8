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


def _subdivide_dense_tile(
    x: np.ndarray,
    y: np.ndarray,
    halo_m: float,
    tile_id: str,
    row: int,
    col: int,
    core_bounds: tuple[float, float, float, float],
    in_core_mask: np.ndarray,
    is_right_edge: bool,
    is_top_edge: bool,
    max_halo_points: int | None,
    min_tile_size_m: float,
) -> list[TileSpec]:
    """Recursively split an oversized tile into quadrants while keeping core masks disjoint."""
    cx0, cy0, cx1, cy1 = core_bounds
    hx0, hy0, hx1, hy1 = cx0 - halo_m, cy0 - halo_m, cx1 + halo_m, cy1 + halo_m
    in_halo = (x >= hx0) & (x <= hx1) & (y >= hy0) & (y <= hy1)
    halo_indices = np.flatnonzero(in_halo).astype(np.int64)

    dx = cx1 - cx0
    dy = cy1 - cy0
    can_split = (
        max_halo_points is not None
        and len(halo_indices) > max_halo_points
        and (dx > min_tile_size_m or dy > min_tile_size_m)
    )
    if not can_split:
        core_mask = in_core_mask[halo_indices]
        return [
            TileSpec(
                tile_id=tile_id,
                row=row,
                col=col,
                core_bounds=core_bounds,
                halo_bounds=(hx0, hy0, hx1, hy1),
                halo_indices=halo_indices,
                core_mask=core_mask,
            )
        ]

    # Split along axes strictly > min_tile_size_m (or bisect longest axis)
    xs = [(cx0, 0.5 * (cx0 + cx1), False), (0.5 * (cx0 + cx1), cx1, is_right_edge)] if dx > min_tile_size_m else [(cx0, cx1, is_right_edge)]
    ys = [(cy0, 0.5 * (cy0 + cy1), False), (0.5 * (cy0 + cy1), cy1, is_top_edge)] if dy > min_tile_size_m else [(cy0, cy1, is_top_edge)]
    if len(xs) == 1 and len(ys) == 1:
        core_mask = in_core_mask[halo_indices]
        return [
            TileSpec(
                tile_id=tile_id,
                row=row,
                col=col,
                core_bounds=core_bounds,
                halo_bounds=(hx0, hy0, hx1, hy1),
                halo_indices=halo_indices,
                core_mask=core_mask,
            )
        ]

    sub_tiles: list[TileSpec] = []
    q_idx = 0
    for qy0, qy1, q_top in ys:
        q_in_y = (y >= qy0) & ((y <= qy1) if q_top else (y < qy1))
        for qx0, qx1, q_right in xs:
            q_in_x = (x >= qx0) & ((x <= qx1) if q_right else (x < qx1))
            q_core = in_core_mask & q_in_x & q_in_y
            if not np.any(q_core):
                q_idx += 1
                continue
            sub_tiles.extend(
                _subdivide_dense_tile(
                    x,
                    y,
                    halo_m,
                    f"{tile_id}_q{q_idx}",
                    row,
                    col,
                    (qx0, qy0, qx1, qy1),
                    q_core,
                    q_right,
                    q_top,
                    max_halo_points,
                    min_tile_size_m,
                )
            )
            q_idx += 1
    return sub_tiles


def plan_halo_tiles(
    xy: np.ndarray,
    tile_size_m: float = 100.0,
    halo_m: float = 15.0,
    *,
    max_halo_points: int | None = None,
    min_tile_size_m: float = 20.0,
) -> list[TileSpec]:
    """Partition XY coordinates into disjoint core cells with overlapping halo neighborhoods."""
    if tile_size_m <= 0:
        raise ValueError(f"tile_size_m must be > 0, got {tile_size_m}")
    if halo_m < 0:
        raise ValueError(f"halo_m must be >= 0, got {halo_m}")
    if max_halo_points is not None and max_halo_points < 1:
        raise ValueError(f"max_halo_points must be >= 1, got {max_halo_points}")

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
        is_top = row == ny - 1
        cy0 = ymin + row * tile_size_m
        cy1 = ymin + (row + 1) * tile_size_m
        in_y = (y >= cy0) & ((y <= cy1) if is_top else (y < cy1))

        for col in range(nx):
            is_right = col == nx - 1
            cx0 = xmin + col * tile_size_m
            cx1 = xmin + (col + 1) * tile_size_m
            in_x = (x >= cx0) & ((x <= cx1) if is_right else (x < cx1))

            in_core_global = in_x & in_y
            if not np.any(in_core_global):
                continue

            sub_tiles = _subdivide_dense_tile(
                x,
                y,
                halo_m,
                f"r{row:02d}_c{col:02d}",
                row,
                col,
                (cx0, cy0, cx1, cy1),
                in_core_global,
                is_right,
                is_top,
                max_halo_points,
                float(min_tile_size_m),
            )
            for t in sub_tiles:
                assigned_core_count += int(np.sum(t.core_mask))
                tiles.append(t)

    if assigned_core_count != n:
        raise RuntimeError(
            f"Halo tile planner core count mismatch: assigned {assigned_core_count} != {n}"
        )
    return tiles
