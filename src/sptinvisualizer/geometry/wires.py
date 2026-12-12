"""Pass-2 conductor/guard-wire extraction & support child classification (Tower/Utility/Light)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from sptinvisualizer.config.schema import GeometryConfig
from sptinvisualizer.io.extra_bytes import CC_MAX_SAFE_INT
from sptinvisualizer.geometry.catenary_ransac import CatenaryModel, extract_catenaries_ransac
from sptinvisualizer.geometry.supports import (
    SpanHypothesis,
    SupportCandidate,
    detect_pass1_supports,
)
from sptinvisualizer.preprocessing.pca import PcaFeaturesResult


@dataclass
class WireAndSupportResult:
    """Validated 3D catenary wires and child-resolved support structure predictions."""

    wires: list[CatenaryModel]
    supports: list[SupportCandidate]
    span_hypotheses: list[SpanHypothesis]
    wire_class: np.ndarray
    wire_object_id: np.ndarray
    support_class: np.ndarray
    support_asset_type: np.ndarray
    support_object_id: np.ndarray
    support_child_probs: np.ndarray
    wire_likelihood: np.ndarray
    diagnostics: dict[str, Any]


def _classify_guard_vs_conductors(wires: list[CatenaryModel]) -> None:
    """Group parallel wires and label highest overhead shield wire as ASPRS Class 13."""
    if len(wires) < 2:
        return

    cos_tol = float(np.cos(np.deg2rad(12.0)))
    used = [False] * len(wires)
    for i, wi in enumerate(wires):
        if used[i]:
            continue
        used[i] = True
        group = [wi]
        dir_i = np.array(wi.direction_xy, dtype=np.float64)
        mid_i = 0.5 * (np.array(wi.endpoint_a_xyz[:2]) + np.array(wi.endpoint_b_xyz[:2]))
        for j in range(i + 1, len(wires)):
            if used[j]:
                continue
            wj = wires[j]
            dir_j = np.array(wj.direction_xy, dtype=np.float64)
            if abs(float(np.dot(dir_i, dir_j))) < cos_tol:
                continue
            mid_j = 0.5 * (np.array(wj.endpoint_a_xyz[:2]) + np.array(wj.endpoint_b_xyz[:2]))
            perp = np.array([-dir_i[1], dir_i[0]])
            if abs(float(np.dot(mid_j - mid_i, perp))) <= 15.0:
                used[j] = True
                group.append(wj)

        if len(group) >= 3:
            mean_zs = [
                float(0.5 * (w.endpoint_a_xyz[2] + w.endpoint_b_xyz[2])) for w in group
            ]
            order = np.argsort(mean_zs)
            top_idx = int(order[-1])
            second_idx = int(order[-2])
            if (mean_zs[top_idx] - mean_zs[second_idx]) >= 1.5:
                group[top_idx].wire_class = 13


def run_two_pass_wire_and_support(
    xyz: np.ndarray,
    hag: np.ndarray,
    hag_valid: np.ndarray,
    pca: PcaFeaturesResult,
    dales_probs: np.ndarray,
    cfg: GeometryConfig,
    *,
    road_mask: np.ndarray | None = None,
    gridnet_probs: np.ndarray | None = None,
    start_object_id: int = 1,
) -> WireAndSupportResult:
    """Execute Pass-1 support/span localization and Pass-2 catenary RANSAC + child classification."""
    n = len(xyz)
    if n == 0:
        empty_u = np.zeros(0, dtype=np.uint8)
        empty_i = np.zeros(0, dtype=np.int32)
        return WireAndSupportResult(
            wires=[],
            supports=[],
            span_hypotheses=[],
            wire_class=empty_u,
            wire_object_id=empty_i,
            support_class=empty_u.copy(),
            support_asset_type=empty_u.copy(),
            support_object_id=empty_i.copy(),
            support_child_probs=np.zeros((0, 3), dtype=np.float32),
            wire_likelihood=np.zeros(0, dtype=np.float32),
            diagnostics={"total_points": 0},
        )

    # Pass 1: Tentative vertical supports & plausible span hypotheses
    supports, span_hyps = detect_pass1_supports(
        xyz, hag, hag_valid, pca, dales_probs[:, 6], cfg
    )
    span_hints = [
        (supports[sh.support_a_id - 1].centroid_xy, sh.direction_xy) for sh in span_hyps
    ]

    # Pass 2A: Elevated linear wire candidates
    valid_hag = (hag_valid > 0) & np.isfinite(hag)
    neural_wire = dales_probs[:, 4] >= 0.35
    if gridnet_probs is not None:
        neural_wire = neural_wire | (gridnet_probs[:, 1] >= 0.35) | (gridnet_probs[:, 2] >= 0.35)

    wire_cand_mask = (
        valid_hag
        & (hag >= cfg.wire_min_hag_m)
        & (pca.planarity < 0.60)
        & ((pca.linearity >= cfg.wire_min_linearity) | neural_wire)
    )
    # Exclude points already assigned to Pass-1 support shafts
    support_mask = np.zeros(n, dtype=bool)
    for sup in supports:
        support_mask[sup.point_indices] = True
    wire_cand_mask &= ~support_mask

    wire_cand_idx = np.flatnonzero(wire_cand_mask)

    # Pass 2B: 3D Catenary RANSAC
    wires: list[CatenaryModel] = []
    if len(wire_cand_idx) >= cfg.catenary_min_inliers:
        local_wires = extract_catenaries_ransac(
            xyz[wire_cand_idx],
            cfg,
            span_hints=span_hints,
        )
        for w in local_wires:
            w.inlier_indices = wire_cand_idx[w.inlier_indices]
        wires = local_wires
        _classify_guard_vs_conductors(wires)

    wire_class = np.zeros(n, dtype=np.uint8)
    wire_object_id = np.zeros(n, dtype=np.int32)
    wire_likelihood = np.clip(0.35 * dales_probs[:, 4], 0.0, 1.0).astype(np.float32)

    next_obj_id = int(start_object_id)
    for w in wires:
        if next_obj_id >= CC_MAX_SAFE_INT:
            raise ValueError("object_id exceeded CloudCompare < 2^24 limit")
        wire_class[w.inlier_indices] = np.uint8(w.wire_class)
        wire_object_id[w.inlier_indices] = next_obj_id
        wire_likelihood[w.inlier_indices] = 0.92
        w.wire_id = next_obj_id
        next_obj_id += 1

    # Pass 2D: Support refinement & child classification (Tower 15, Utility 64/2, Light 64/3, Abstain 1)
    support_class = np.zeros(n, dtype=np.uint8)
    support_asset_type = np.zeros(n, dtype=np.uint8)
    support_object_id = np.zeros(n, dtype=np.int32)
    # Child probabilities order: [Tower(15), UtilityPole(64/2), LightPole(64/3)]
    support_child_probs = np.full((n, 3), 1.0 / 3.0, dtype=np.float32)

    road_tree = None
    if road_mask is not None and np.any(road_mask):
        road_tree = cKDTree(xyz[road_mask, :2])

    attached_count = 0
    tower_count = 0
    utility_count = 0
    light_count = 0
    abstained_support_count = 0

    for sup in supports:
        if next_obj_id >= CC_MAX_SAFE_INT:
            raise ValueError("object_id exceeded CloudCompare < 2^24 limit")
        obj_id = next_obj_id
        next_obj_id += 1
        support_object_id[sup.point_indices] = obj_id

        c_xy = np.array(sup.centroid_xy, dtype=np.float64)
        sup_z_max = float(np.max(xyz[sup.point_indices, 2]))
        width_m = sup.footprint_radius_m * 2.0
        attach_radius = 6.0 if width_m >= cfg.tower_min_footprint_m else 3.0

        # Check both span endpoints and mid-span catenary passage above support shaft
        has_wire_attach = False
        for w in wires:
            ax, ay = w.anchor_xy
            ux, uy = w.direction_xy
            dx = float(c_xy[0] - ax)
            dy = float(c_xy[1] - ay)
            s_proj = dx * ux + dy * uy
            d_perp = abs(-dx * uy + dy * ux)
            if (w.s_min - attach_radius) <= s_proj <= (w.s_max + attach_radius) and d_perp <= attach_radius:
                z_wire = float(w.evaluate_xyz(np.array([np.clip(s_proj, w.s_min, w.s_max)]))[0, 2])
                if abs(z_wire - sup_z_max) <= 4.0 or (sup_z_max - 3.0 <= z_wire <= sup_z_max + 4.0):
                    has_wire_attach = True
                    attached_count += 1
                    break

        pylon_mean = (
            float(np.mean(gridnet_probs[sup.point_indices, 0]))
            if gridnet_probs is not None
            else 0.0
        )
        is_tower = (
            (
                sup.hag_max >= cfg.tower_min_hag_max_m
                and width_m >= cfg.tower_min_footprint_m
                and len(sup.point_indices) >= cfg.tower_min_points
            )
            or (pylon_mean >= 0.50)
        )

        near_road = False
        if road_tree is not None:
            d_road, _ = road_tree.query(c_xy)
            near_road = float(d_road) <= cfg.light_pole_road_buffer_m

        if is_tower:
            support_class[sup.point_indices] = 15
            support_asset_type[sup.point_indices] = 1
            support_child_probs[sup.point_indices] = np.array([0.90, 0.08, 0.02], dtype=np.float32)
            tower_count += 1
        elif has_wire_attach and width_m <= max(cfg.utility_pole_max_width_m, 1.8):
            support_class[sup.point_indices] = 64
            support_asset_type[sup.point_indices] = 2
            support_child_probs[sup.point_indices] = np.array([0.05, 0.88, 0.07], dtype=np.float32)
            utility_count += 1
        elif (not has_wire_attach) and near_road:
            support_class[sup.point_indices] = 64
            support_asset_type[sup.point_indices] = 3
            support_child_probs[sup.point_indices] = np.array([0.02, 0.13, 0.85], dtype=np.float32)
            light_count += 1
        else:
            # Ambiguous support without attachment or road context: abstain to ASPRS 1
            support_class[sup.point_indices] = 1
            support_asset_type[sup.point_indices] = 0
            support_child_probs[sup.point_indices] = np.array([0.20, 0.40, 0.40], dtype=np.float32)
            abstained_support_count += 1

    diagnostics: dict[str, Any] = {
        "total_points": n,
        "pass1_supports": len(supports),
        "pass1_span_hypotheses": len(span_hyps),
        "wire_candidate_points": int(len(wire_cand_idx)),
        "extracted_wires": len(wires),
        "conductor_wires": sum(1 for w in wires if w.wire_class == 14),
        "guard_wires": sum(1 for w in wires if w.wire_class == 13),
        "wire_attached_supports": attached_count,
        "towers_15": tower_count,
        "utility_poles_64_2": utility_count,
        "light_poles_64_3": light_count,
        "abstained_supports_1": abstained_support_count,
    }

    return WireAndSupportResult(
        wires=wires,
        supports=supports,
        span_hypotheses=span_hyps,
        wire_class=wire_class,
        wire_object_id=wire_object_id,
        support_class=support_class,
        support_asset_type=support_asset_type,
        support_object_id=support_object_id,
        support_child_probs=support_child_probs,
        wire_likelihood=wire_likelihood,
        diagnostics=diagnostics,
    )
