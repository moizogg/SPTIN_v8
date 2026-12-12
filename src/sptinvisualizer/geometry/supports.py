"""Pass-1 anisotropic vertical support localization & plausible span pairing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from sptinvisualizer.config.schema import GeometryConfig
from sptinvisualizer.preprocessing.pca import PcaFeaturesResult


@dataclass
class SupportCandidate:
    """Tentative vertical support structure candidate from Pass-1 slicing."""

    support_id: int
    centroid_xy: tuple[float, float]
    hag_min: float
    hag_max: float
    footprint_radius_m: float
    point_indices: np.ndarray
    dales_pole_prob_mean: float
    vertical_fill_ratio: float
    has_canopy_crown: bool


@dataclass
class SpanHypothesis:
    """Plausible Pass-1 span pair between two tentative supports (not assumed electrified)."""

    support_a_id: int
    support_b_id: int
    length_m: float
    direction_xy: tuple[float, float]
    midpoint_xy: tuple[float, float]


def _cluster_xy(pts_xy: np.ndarray, radius_m: float) -> list[np.ndarray]:
    n = len(pts_xy)
    if n == 0:
        return []
    tree = cKDTree(pts_xy)
    nbrs = tree.query_ball_point(pts_xy, r=radius_m)
    visited = np.zeros(n, dtype=bool)
    clusters: list[np.ndarray] = []
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        q: deque[int] = deque([i])
        comp: list[int] = [i]
        while q:
            cur = q.popleft()
            for nb in nbrs[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
                    comp.append(nb)
        clusters.append(np.array(comp, dtype=np.int64))
    return clusters


def detect_pass1_supports(
    xyz: np.ndarray,
    hag: np.ndarray,
    hag_valid: np.ndarray,
    pca: PcaFeaturesResult,
    dales_pole_prob: np.ndarray,
    cfg: GeometryConfig,
) -> tuple[list[SupportCandidate], list[SpanHypothesis]]:
    """Detect tentative vertical supports via anisotropic vertical slicing and reject tree trunks."""
    n = len(xyz)
    if n == 0:
        return [], []

    valid_hag = (hag_valid > 0) & np.isfinite(hag)
    cand_mask = valid_hag & (hag >= 0.25) & (
        (dales_pole_prob >= 0.30)
        | ((pca.verticality >= 0.65) & (pca.planarity <= 0.55) & (pca.linearity <= 0.85))
    )
    cand_idx = np.flatnonzero(cand_mask)
    if len(cand_idx) < 5:
        return [], []

    cluster_r = float(cfg.support_radius_xy_m)
    raw_clusters = _cluster_xy(xyz[cand_idx, :2], radius_m=cluster_r)

    # Merge adjacent lattice-tower leg clusters within 2.5 m when both reach tall tower heights
    clusters = [cand_idx[c] for c in raw_clusters if len(c) >= 5]
    if len(clusters) > 1:
        merged: list[np.ndarray] = []
        used = [False] * len(clusters)
        for i, ci in enumerate(clusters):
            if used[i]:
                continue
            used[i] = True
            group = [ci]
            if float(np.max(hag[ci])) >= cfg.tower_min_hag_max_m * 0.8:
                cxy_i = np.mean(xyz[ci, :2], axis=0)
                for j in range(i + 1, len(clusters)):
                    if used[j]:
                        continue
                    cj = clusters[j]
                    if float(np.max(hag[cj])) >= cfg.tower_min_hag_max_m * 0.8:
                        cxy_j = np.mean(xyz[cj, :2], axis=0)
                        if float(np.linalg.norm(cxy_i - cxy_j)) <= 5.0:
                            used[j] = True
                            group.append(cj)
            merged.append(np.concatenate(group))
        clusters = merged

    all_xy_tree = cKDTree(xyz[:, :2])
    supports: list[SupportCandidate] = []

    for pts_idx in clusters:
        if len(pts_idx) < 5:
            continue
        h_vals = hag[pts_idx]
        hag_min = float(np.min(h_vals))
        hag_max = float(np.max(h_vals))
        if hag_min > cfg.support_max_hag_min_m or hag_max < cfg.support_min_hag_max_m:
            continue

        c_xy = np.mean(xyz[pts_idx, :2], axis=0)
        dists_xy = np.linalg.norm(xyz[pts_idx, :2] - c_xy, axis=1)
        footprint_r = float(np.percentile(dists_xy, 80))

        # Vertical slicing bin occupancy check
        span_h = max(hag_max - hag_min, cfg.support_bin_height_m)
        n_bins = max(2, int(np.ceil(span_h / cfg.support_bin_height_m)))
        occ = len(
            np.unique(np.clip(np.floor((h_vals - hag_min) / cfg.support_bin_height_m), 0, n_bins - 1))
        )
        fill_ratio = float(occ) / float(n_bins)
        if fill_ratio < 0.45:
            continue

        # Canopy-crown rejection around compact narrow shafts (excludes tree trunks)
        has_crown = False
        if footprint_r * 2.0 < cfg.tower_min_footprint_m:
            annulus_idx = np.array(
                all_xy_tree.query_ball_point(c_xy, r=cfg.support_canopy_reject_r_m + 1.0),
                dtype=np.int64,
            )
            if len(annulus_idx) > 0:
                in_cluster = np.isin(annulus_idx, pts_idx)
                annulus_idx = annulus_idx[~in_cluster]
                if len(annulus_idx) > 0:
                    d_ann = np.linalg.norm(xyz[annulus_idx, :2] - c_xy, axis=1)
                    upper_h = hag_min + 0.55 * (hag_max - hag_min)
                    crown_pts = annulus_idx[
                        (d_ann > cfg.support_radius_xy_m)
                        & (d_ann <= cfg.support_canopy_reject_r_m + 1.0)
                        & valid_hag[annulus_idx]
                        & (hag[annulus_idx] >= upper_h)
                        & (pca.verticality[annulus_idx] < 0.55)
                    ]
                    if len(crown_pts) >= 12:
                        has_crown = True

        if has_crown:
            continue

        supports.append(
            SupportCandidate(
                support_id=len(supports) + 1,
                centroid_xy=(float(c_xy[0]), float(c_xy[1])),
                hag_min=hag_min,
                hag_max=hag_max,
                footprint_radius_m=footprint_r,
                point_indices=pts_idx,
                dales_pole_prob_mean=float(np.mean(dales_pole_prob[pts_idx])),
                vertical_fill_ratio=fill_ratio,
                has_canopy_crown=False,
            )
        )

    # Plausible span hypotheses (strictly candidate pairs; never assumed electrified)
    span_hyps: list[SpanHypothesis] = []
    for i in range(len(supports)):
        ax, ay = supports[i].centroid_xy
        for j in range(i + 1, len(supports)):
            bx, by = supports[j].centroid_xy
            dx, dy = bx - ax, by - ay
            length = float(np.hypot(dx, dy))
            if cfg.span_min_length_m <= length <= cfg.span_max_length_m:
                ux, uy = dx / length, dy / length
                if ux < 0 or (abs(ux) < 1e-9 and uy < 0):
                    ux, uy = -ux, -uy
                span_hyps.append(
                    SpanHypothesis(
                        support_a_id=supports[i].support_id,
                        support_b_id=supports[j].support_id,
                        length_m=length,
                        direction_xy=(ux, uy),
                        midpoint_xy=((ax + bx) * 0.5, (ay + by) * 0.5),
                    )
                )

    return supports, span_hyps
