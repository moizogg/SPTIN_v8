"""Locally calibrated deterministic building roof refinement & overhang vegetation removal."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from sptinvisualizer.config.schema import GeometryConfig
from sptinvisualizer.io.extra_bytes import CC_MAX_SAFE_INT
from sptinvisualizer.preprocessing.pca import PcaFeaturesResult


@dataclass
class RoofRefinementResult:
    """Refined building roof masks, overhang vegetation mask, and instance IDs."""

    refined_building_mask: np.ndarray
    overhang_veg_mask: np.ndarray
    roof_object_id: np.ndarray
    building_likelihood: np.ndarray
    plane_count: int
    diagnostics: dict[str, Any]


def _estimate_footprint_area_m2(xy: np.ndarray, cell_m: float = 1.0) -> float:
    if len(xy) < 3:
        return 0.0
    cells = np.floor(xy / cell_m).astype(np.int64)
    n_cells = len(np.unique(cells, axis=0))
    return float(n_cells) * (cell_m * cell_m)


def _fit_plane_svd(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    norm = float(np.linalg.norm(normal))
    if norm > 0:
        normal = normal / norm
    if normal[2] < 0:
        normal = -normal
    return centroid, normal


def _compute_green_veg_mask(rgb: np.ndarray | None, n: int) -> np.ndarray:
    """Detect green foliage via Excess Green (ExG = 2G - R - B) on 8/16-bit or normalized RGB."""
    if rgb is None or len(rgb) != n or n == 0:
        return np.zeros(n, dtype=bool)
    rgb_f = np.asarray(rgb, dtype=np.float32)
    max_val = float(np.max(rgb_f))
    if max_val > 255.0:
        rgb_f = rgb_f / 65535.0
    elif max_val > 1.0:
        rgb_f = rgb_f / 255.0
    rgb_f = np.clip(rgb_f, 0.0, 1.0)
    r, g, b = rgb_f[:, 0], rgb_f[:, 1], rgb_f[:, 2]
    exg = (2.0 * g) - r - b
    return (exg >= 0.14) & (g > (r + 0.04)) & (g > (b + 0.04))


def _group_touching_facets(
    xyz: np.ndarray,
    facets: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    connect_radius_m: float = 1.5,
) -> list[list[int]]:
    """Group candidate planar roof facets whose 3D inlier sets touch within connect_radius_m."""
    m = len(facets)
    if m == 0:
        return []
    trees = [cKDTree(xyz[f[0]]) for f in facets]
    adj: list[list[int]] = [[] for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            hits = trees[i].query_ball_tree(trees[j], r=connect_radius_m)
            if any(len(h) > 0 for h in hits):
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * m
    groups: list[list[int]] = []
    for i in range(m):
        if visited[i]:
            continue
        visited[i] = True
        q: deque[int] = deque([i])
        grp: list[int] = [i]
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
                    grp.append(nb)
        groups.append(grp)
    return groups


def refine_building_roofs(
    xyz: np.ndarray,
    hag: np.ndarray,
    hag_valid: np.ndarray,
    pca: PcaFeaturesResult,
    dales_building_prob: np.ndarray,
    return_number: np.ndarray,
    number_of_returns: np.ndarray,
    cfg: GeometryConfig,
    *,
    has_valid_returns: bool = True,
    start_object_id: int = 1,
    rgb: np.ndarray | None = None,
) -> RoofRefinementResult:
    """Refine building roof planes via valid-HAG gate, smoothness region growing, and overhang removal."""
    n = len(xyz)
    if n == 0:
        empty_b = np.zeros(0, dtype=bool)
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        return RoofRefinementResult(
            refined_building_mask=empty_b,
            overhang_veg_mask=empty_b.copy(),
            roof_object_id=empty_i,
            building_likelihood=empty_f,
            plane_count=0,
            diagnostics={"total_points": 0, "accepted_planes": 0},
        )

    valid_hag_mask = (hag_valid > 0) & np.isfinite(hag)
    elev_gate = np.zeros(n, dtype=bool)
    elev_gate[valid_hag_mask] = (hag[valid_hag_mask] >= cfg.roof_min_hag_m) | (
        (hag[valid_hag_mask] >= cfg.roof_shed_min_hag_m)
        & (dales_building_prob[valid_hag_mask] >= 0.70)
    )
    # Unknown HAG fallback relies strictly on high neural + planar cues (never HAG=0)
    unknown_hag_mask = ~valid_hag_mask
    elev_gate[unknown_hag_mask] = (dales_building_prob[unknown_hag_mask] >= 0.65) & (
        pca.planarity[unknown_hag_mask] >= 0.60
    )

    green_veg_mask = _compute_green_veg_mask(rgb, n)

    seed_mask = (
        elev_gate
        & (pca.planarity >= 0.45)
        & (pca.verticality <= 0.65)
        & ((dales_building_prob >= 0.35) | (pca.planarity >= 0.70))
        & ((~green_veg_mask) | (dales_building_prob >= 0.85))
    )
    seed_idx = np.flatnonzero(seed_mask)

    refined_mask = np.zeros(n, dtype=bool)
    overhang_mask = np.zeros(n, dtype=bool)
    roof_object_id = np.zeros(n, dtype=np.int32)
    building_likelihood = np.clip(0.35 * dales_building_prob, 0.0, 1.0).astype(np.float32)

    if len(seed_idx) < 10:
        return RoofRefinementResult(
            refined_building_mask=refined_mask,
            overhang_veg_mask=overhang_mask,
            roof_object_id=roof_object_id,
            building_likelihood=building_likelihood,
            plane_count=0,
            diagnostics={"total_points": n, "seed_count": int(len(seed_idx)), "accepted_planes": 0},
        )

    seed_xyz = xyz[seed_idx]
    seed_normals = pca.normals[seed_idx]
    cos_thresh = float(np.cos(np.deg2rad(cfg.roof_normal_angle_deg)))
    tree = cKDTree(seed_xyz)
    neighbors_list = tree.query_ball_point(seed_xyz, r=1.5)

    visited = np.zeros(len(seed_idx), dtype=bool)
    components: list[np.ndarray] = []
    for i in range(len(seed_idx)):
        if visited[i]:
            continue
        visited[i] = True
        queue: deque[int] = deque([i])
        comp: list[int] = [i]
        while queue:
            cur = queue.popleft()
            n_cur = seed_normals[cur]
            for nb in neighbors_list[cur]:
                if visited[nb]:
                    continue
                if abs(float(np.dot(n_cur, seed_normals[nb]))) >= cos_thresh:
                    visited[nb] = True
                    queue.append(nb)
                    comp.append(nb)
        if len(comp) >= 10:
            components.append(seed_idx[np.array(comp, dtype=np.int64)])

    xyz_xy_tree = cKDTree(xyz[:, :2])
    wall_elev_gate = np.zeros(n, dtype=bool)
    wall_elev_gate[valid_hag_mask] = hag[valid_hag_mask] >= 0.30
    wall_elev_gate[unknown_hag_mask] = (dales_building_prob[unknown_hag_mask] >= 0.55) & (
        pca.planarity[unknown_hag_mask] >= 0.55
    )
    wall_candidates = (
        wall_elev_gate
        & (np.abs(pca.normals[:, 2]) < 0.30)
        & (pca.planarity > 0.45)
        & ((~green_veg_mask) | (dales_building_prob >= 0.85))
    )

    candidate_facets: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for comp_idx in components:
        centroid, normal = _fit_plane_svd(xyz[comp_idx])
        if abs(float(normal[2])) < 0.35:
            # Exclude vertical wall fragments from roof facets; handled by wall attachment below.
            continue
        signed_d = (xyz[comp_idx] - centroid) @ normal
        inliers = comp_idx[np.abs(signed_d) <= cfg.roof_plane_dist_m]
        if len(inliers) < 10 or (len(inliers) / max(len(comp_idx), 1)) < 0.50:
            continue
        candidate_facets.append((inliers, centroid, normal))

    building_groups = _group_touching_facets(xyz, candidate_facets, connect_radius_m=1.5)

    next_obj_id = int(start_object_id)
    accepted_planes = 0
    accepted_buildings = 0

    for grp in building_groups:
        group_inliers = np.unique(np.concatenate([candidate_facets[idx][0] for idx in grp]))
        area_m2 = _estimate_footprint_area_m2(xyz[group_inliers, :2], cell_m=1.0)
        if area_m2 < cfg.roof_min_area_m2:
            continue

        if next_obj_id >= CC_MAX_SAFE_INT:
            raise ValueError("object_id exceeded CloudCompare < 2^24 limit")

        accepted_buildings += 1
        obj_id = next_obj_id
        next_obj_id += 1

        group_plane_inliers: list[np.ndarray] = []
        for idx in grp:
            inliers, centroid, normal = candidate_facets[idx]
            accepted_planes += 1

            # Expand plane inliers to include nearby roof-edge points within plane distance tolerance
            # (recovers roof edges where local PCA knn mixed with adjacent walls)
            inlier_xy_tree = cKDTree(xyz[inliers, :2])
            edge_cand_mask = np.zeros(n, dtype=bool)
            for p_idx_list in inlier_xy_tree.query_ball_tree(xyz_xy_tree, r=1.2):
                edge_cand_mask[p_idx_list] = True
            edge_cand_idx = np.flatnonzero(
                edge_cand_mask
                & (elev_gate | (unknown_hag_mask & (dales_building_prob >= 0.65)))
                & (~overhang_mask)
                & ((~green_veg_mask) | (dales_building_prob >= 0.85))
                & (np.abs(pca.normals[:, 2]) >= 0.30)
                & (np.abs((xyz - centroid) @ normal) <= cfg.roof_plane_dist_m)
            )
            all_plane_inliers = np.unique(np.concatenate([inliers, edge_cand_idx]))
            group_plane_inliers.append(all_plane_inliers)

            refined_mask[all_plane_inliers] = True
            roof_object_id[all_plane_inliers] = obj_id
            building_likelihood[all_plane_inliers] = np.maximum(
                building_likelihood[all_plane_inliers],
                np.clip(0.55 + 0.45 * pca.planarity[all_plane_inliers], 0.0, 1.0),
            )

            # Overhanging vegetation removal above the fitted roof plane
            inlier_xy_tree = cKDTree(xyz[all_plane_inliers, :2])
            nearby_mask = np.zeros(n, dtype=bool)
            for p_idx_list in inlier_xy_tree.query_ball_tree(xyz_xy_tree, r=1.0):
                nearby_mask[p_idx_list] = True
            nearby_mask[all_plane_inliers] = False

            nearby_idx = np.flatnonzero(nearby_mask)
            if len(nearby_idx) > 0:
                above_dist = (xyz[nearby_idx] - centroid) @ normal
                is_above = above_dist > cfg.roof_overhang_dist_m
                rgb_veg = green_veg_mask[nearby_idx] & (pca.planarity[nearby_idx] < 0.65)
                if has_valid_returns:
                    return_veg = (return_number[nearby_idx] == 1) & (number_of_returns[nearby_idx] > 1)
                    geom_veg = (pca.scattering[nearby_idx] >= 0.20) & (pca.planarity[nearby_idx] < 0.45)
                    is_overhang = is_above & (return_veg | geom_veg | rgb_veg)
                else:
                    # Zero-return regime (Sample PCD las.las): scattering + RGB Excess Green guard
                    is_overhang = is_above & (
                        ((pca.planarity[nearby_idx] < 0.45) & (pca.scattering[nearby_idx] >= 0.15))
                        | rgb_veg
                    )
                overhang_idx = nearby_idx[is_overhang]
                overhang_mask[overhang_idx] = True
                refined_mask[overhang_idx] = False
                building_likelihood[overhang_idx] = np.minimum(building_likelihood[overhang_idx], 0.15)

        # Wall connectivity: attach nearby vertical planar wall points down to HAG >= 0.30 m
        combined_inliers = np.unique(np.concatenate(group_plane_inliers))
        roof_z_max = float(np.max(xyz[combined_inliers, 2]))
        grp_xy_tree = cKDTree(xyz[combined_inliers, :2])
        wall_near = np.zeros(n, dtype=bool)
        for p_idx_list in grp_xy_tree.query_ball_tree(xyz_xy_tree, r=1.2):
            wall_near[p_idx_list] = True
        wall_idx = np.flatnonzero(
            wall_near
            & wall_candidates
            & (~overhang_mask)
            & (~refined_mask)
            & (xyz[:, 2] <= roof_z_max + 0.15)
        )
        if len(wall_idx) > 0:
            refined_mask[wall_idx] = True
            roof_object_id[wall_idx] = obj_id
            building_likelihood[wall_idx] = np.maximum(building_likelihood[wall_idx], 0.80)

    diagnostics: dict[str, Any] = {
        "total_points": n,
        "seed_count": int(len(seed_idx)),
        "component_count": len(components),
        "building_count": accepted_buildings,
        "accepted_planes": accepted_planes,
        "refined_building_points": int(np.sum(refined_mask)),
        "overhang_veg_points": int(np.sum(overhang_mask)),
        "green_veg_points": int(np.sum(green_veg_mask)),
        "has_valid_returns": bool(has_valid_returns),
    }
    return RoofRefinementResult(
        refined_building_mask=refined_mask,
        overhang_veg_mask=overhang_mask,
        roof_object_id=roof_object_id,
        building_likelihood=building_likelihood,
        plane_count=accepted_planes,
        diagnostics=diagnostics,
    )
