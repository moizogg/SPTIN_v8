"""Five-stage hierarchical ontology-first calibration, pooling, and abstention resolver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sptinvisualizer.config.schema import FusionConfig
from sptinvisualizer.fusion.calibration import TemperatureScaler
from sptinvisualizer.fusion.jsd import ontology_aligned_jsd
from sptinvisualizer.fusion.ontology import (
    COMPETENCE_MASKS,
    IDX_BUILDING,
    IDX_OTHER,
    IDX_SUPPORT,
    IDX_TERRAIN,
    IDX_VEG,
    IDX_WIRE,
    PARENT_CLASSES,
    map_dales_to_parent_probs,
    map_gridnet_to_parent_probs,
    map_smrf_csf_to_terrain_prob,
)
from sptinvisualizer.geometry.roads import RoadEvidenceResult
from sptinvisualizer.geometry.roofs import RoofRefinementResult
from sptinvisualizer.geometry.wires import WireAndSupportResult
from sptinvisualizer.io.extra_bytes import DiagnosticExtraBytes

SRC_UNASSIGNED = 0
SRC_DALES_SPT = 1
SRC_SMRF_CSF = 2
SRC_GRIDNET_SPT = 3
SRC_GEOM_ROOF = 4
SRC_GEOM_WIRE = 5
SRC_GEOM_SUPPORT = 6
SRC_ABSTAINED = 7


@dataclass
class HierarchicalFusionResult:
    """Unified classification labels, Extra Bytes, aligned parent posteriors, and diagnostics."""

    classification: np.ndarray
    extra_bytes: DiagnosticExtraBytes
    parent_probs: np.ndarray
    calibration_applied: bool
    diagnostics: dict[str, Any]


def _pool_probs_by_object(probs: np.ndarray, object_ids: np.ndarray) -> np.ndarray:
    """Average probability vectors across points sharing each positive object_id."""
    out = probs.copy()
    valid = object_ids > 0
    if not np.any(valid):
        return out
    for oid in np.unique(object_ids[valid]):
        mask = object_ids == oid
        out[mask] = np.mean(probs[mask], axis=0, keepdims=True)
    return out


def resolve_hierarchical_fusion(
    dales_probs: np.ndarray,
    smrf_mask: np.ndarray,
    csf_mask: np.ndarray,
    hag: np.ndarray,
    hag_valid: np.ndarray,
    anomaly_flag: np.ndarray,
    cfg: FusionConfig,
    *,
    roof_result: RoofRefinementResult | None = None,
    wire_support_result: WireAndSupportResult | None = None,
    road_result: RoadEvidenceResult | None = None,
    gridnet_probs: np.ndarray | None = None,
    calibrators: dict[str, TemperatureScaler] | None = None,
) -> HierarchicalFusionResult:
    """Resolve final ASPRS classes via ontology alignment, calibration, pooling, and JSD abstention."""
    n = len(dales_probs)
    num_parents = len(PARENT_CLASSES)

    # Stage 1 & 2: Ontology alignment + optional post-hoc temperature calibration
    dales_for_parent = dales_probs
    calibration_applied = False
    if calibrators and "dales_spt" in calibrators and calibrators["dales_spt"].fitted:
        dales_for_parent = calibrators["dales_spt"].transform(dales_probs, from_logits=False)
        calibration_applied = True
    p_dales = map_dales_to_parent_probs(dales_for_parent)
    m_dales = COMPETENCE_MASKS["dales_spt"]

    p_smrf = map_smrf_csf_to_terrain_prob(smrf_mask, csf_mask)
    m_smrf = COMPETENCE_MASKS["smrf_csf"]

    expert_probs: list[np.ndarray] = [p_dales, p_smrf]
    expert_masks: list[np.ndarray] = [m_dales, m_smrf]
    expert_weights: list[np.ndarray] = [
        np.where(m_dales > 0, 1.0, 0.0).astype(np.float32),
        np.where(m_smrf > 0, 1.15, 0.0).astype(np.float32),
    ]

    # Geometry expert probabilities in parent space
    p_geom = np.zeros((n, num_parents), dtype=np.float32)
    w_geom = np.zeros((n, num_parents), dtype=np.float32)
    if roof_result is not None:
        p_geom[:, IDX_BUILDING] = roof_result.building_likelihood
        w_geom[roof_result.refined_building_mask, IDX_BUILDING] = 1.25
        w_geom[roof_result.overhang_veg_mask, IDX_BUILDING] = 1.25
    if wire_support_result is not None:
        p_geom[:, IDX_WIRE] = wire_support_result.wire_likelihood
        w_geom[wire_support_result.wire_class > 0, IDX_WIRE] = 1.35
        has_sup = (wire_support_result.support_class == 15) | (wire_support_result.support_class == 64)
        p_geom[has_sup, IDX_SUPPORT] = 0.90
        w_geom[has_sup, IDX_SUPPORT] = 1.25

    if np.any(w_geom > 0):
        expert_probs.append(p_geom)
        expert_masks.append((w_geom > 0).astype(np.float32))
        expert_weights.append(w_geom)

    # Optional Gate-8 GridNet-HD specialist
    gridnet_cal = gridnet_probs
    if gridnet_probs is not None:
        if calibrators and "gridnet_spt" in calibrators and calibrators["gridnet_spt"].fitted:
            gridnet_cal = calibrators["gridnet_spt"].transform(gridnet_probs, from_logits=False)
            calibration_applied = True
        p_grid = map_gridnet_to_parent_probs(gridnet_cal)
        m_grid = COMPETENCE_MASKS["gridnet_spt"]
        expert_probs.append(p_grid)
        expert_masks.append(m_grid)
        expert_weights.append(np.where(m_grid > 0, 1.0, 0.0).astype(np.float32))

    # Stage 3A: Competence-weighted parent fusion
    numer = np.zeros((n, num_parents), dtype=np.float32)
    denom = np.zeros((n, num_parents), dtype=np.float32)
    for ep, ew in zip(expert_probs, expert_weights):
        ew_2d = ew[None, :] if ew.ndim == 1 else ew
        numer += ep * ew_2d
        denom += ew_2d

    parent_probs = np.where(denom > 0, numer / np.maximum(denom, 1e-6), 0.0).astype(np.float32)
    row_sums = np.sum(parent_probs, axis=1, keepdims=True)
    parent_probs = np.where(row_sums > 1e-6, parent_probs / np.maximum(row_sums, 1e-6), parent_probs)

    # Stage 4: Object-level posterior pooling across validated objects
    merged_object_id = np.zeros(n, dtype=np.int32)
    if roof_result is not None:
        roof_keep = roof_result.refined_building_mask & (~roof_result.overhang_veg_mask)
        merged_object_id[roof_keep] = roof_result.roof_object_id[roof_keep]
    if wire_support_result is not None:
        w_mask = wire_support_result.wire_object_id > 0
        merged_object_id[w_mask] = wire_support_result.wire_object_id[w_mask]
        s_mask = wire_support_result.support_object_id > 0
        merged_object_id[s_mask] = wire_support_result.support_object_id[s_mask]

    parent_probs = _pool_probs_by_object(parent_probs, merged_object_id)

    # Stage 5A: Ontology-aligned JSD
    disagreement = ontology_aligned_jsd(expert_probs, expert_masks)

    # Stage 3B: Factorized parent -> child decision
    parent_pred = np.argmax(parent_probs, axis=1)
    parent_conf = np.max(parent_probs, axis=1).astype(np.float32)

    out_cls = np.ones(n, dtype=np.uint8)
    cls_source = np.full(n, SRC_ABSTAINED, dtype=np.uint8)
    asset_type = np.zeros(n, dtype=np.uint8)
    final_conf = parent_conf.copy()

    # Valid HAG mask for height-gated classes
    valid_hag = (hag_valid > 0) & np.isfinite(hag)

    # 1. Terrain surface parent -> Ground (2) vs Road (11) strictly via independent child cues
    is_terrain = parent_pred == IDX_TERRAIN
    road_score = np.zeros(n, dtype=np.float32)
    if road_result is not None:
        road_score = np.maximum(road_score, road_result.road_likelihood)
    if gridnet_cal is not None:
        # GridNet class 8 = Impervious soil (Road)
        imp = np.asarray(gridnet_cal[:, 8], dtype=np.float32)
        road_score = 0.6 * road_score + 0.4 * imp if road_result is not None else imp

    is_road = is_terrain & (road_score >= 0.55)
    is_ground = is_terrain & (~is_road)
    out_cls[is_ground] = 2
    cls_source[is_ground] = np.where(smrf_mask[is_ground] & csf_mask[is_ground], SRC_SMRF_CSF, SRC_DALES_SPT)
    out_cls[is_road] = 11
    cls_source[is_road] = SRC_GRIDNET_SPT if (gridnet_cal is not None and road_result is None) else SRC_SMRF_CSF
    final_conf[is_road] = np.clip(parent_probs[is_road, IDX_TERRAIN] * road_score[is_road], 0.0, 1.0)

    # 2. Building (6) with overhang tree stripping
    is_bldg = (parent_pred == IDX_BUILDING) | (
        roof_result.refined_building_mask if roof_result is not None else False
    )
    if roof_result is not None:
        is_bldg = is_bldg & (~roof_result.overhang_veg_mask)
        oh_veg = roof_result.overhang_veg_mask & valid_hag
        out_cls[oh_veg] = 5
        cls_source[oh_veg] = SRC_GEOM_ROOF
    out_cls[is_bldg] = 6
    cls_source[is_bldg] = (
        np.where(roof_result.refined_building_mask[is_bldg], SRC_GEOM_ROOF, SRC_DALES_SPT)
        if roof_result is not None
        else SRC_DALES_SPT
    )

    # 3. Vegetation -> 3 / 4 / 5 strictly where hag_valid > 0; unknown HAG abstains to 1
    is_veg = (parent_pred == IDX_VEG) & (~is_bldg) & (~is_terrain)
    veg_ok = is_veg & valid_hag
    out_cls[veg_ok & (hag < 0.5)] = 3
    out_cls[veg_ok & (hag >= 0.5) & (hag < 2.0)] = 4
    out_cls[veg_ok & (hag >= 2.0)] = 5
    cls_source[veg_ok] = SRC_DALES_SPT

    # 4. Wires (14 Conductor / 13 Guard Wire)
    if wire_support_result is not None:
        w_active = wire_support_result.wire_class > 0
        out_cls[w_active] = wire_support_result.wire_class[w_active]
        cls_source[w_active] = SRC_GEOM_WIRE
        final_conf[w_active] = np.maximum(parent_probs[w_active, IDX_WIRE], 0.85)
    elif gridnet_cal is not None:
        w_parent = parent_pred == IDX_WIRE
        is_guard = w_parent & (gridnet_cal[:, 2] > gridnet_cal[:, 1])
        out_cls[w_parent & (~is_guard)] = 14
        out_cls[is_guard] = 13
        cls_source[w_parent] = SRC_GRIDNET_SPT

    # 5. Support structure parent -> Tower (15/1), Utility (64/2), Light (64/3), or abstain (1)
    if wire_support_result is not None:
        s_active = (wire_support_result.support_class == 15) | (
            wire_support_result.support_class == 64
        )
        s_probs = wire_support_result.support_child_probs.copy()
        if gridnet_cal is not None:
            # Blend GridNet Pylone (class 0) into Tower child channel
            pylon_p = np.asarray(gridnet_cal[:, 0], dtype=np.float32)
            s_probs[:, 0] = 0.5 * s_probs[:, 0] + 0.5 * pylon_p
            s_probs = s_probs / np.maximum(np.sum(s_probs, axis=1, keepdims=True), 1e-6)
        s_probs = _pool_probs_by_object(s_probs, wire_support_result.support_object_id)

        child_best = np.argmax(s_probs, axis=1)
        child_conf = np.max(s_probs, axis=1)
        resolved = s_active & (child_conf >= 0.55)

        out_cls[resolved & (child_best == 0)] = 15
        asset_type[resolved & (child_best == 0)] = 1
        out_cls[resolved & (child_best == 1)] = 64
        asset_type[resolved & (child_best == 1)] = 2
        out_cls[resolved & (child_best == 2)] = 64
        asset_type[resolved & (child_best == 2)] = 3
        cls_source[resolved] = SRC_GEOM_SUPPORT
        final_conf[resolved] = np.clip(
            parent_probs[resolved, IDX_SUPPORT] * child_conf[resolved], 0.0, 1.0
        )

        # Ambiguous supports abstain cleanly to Class 1
        s_ambig = (wire_support_result.support_object_id > 0) & (~resolved)
        out_cls[s_ambig] = 1
        asset_type[s_ambig] = 0
        cls_source[s_ambig] = SRC_ABSTAINED
    else:
        # Without independent child support evidence, never arbitrarily split DALES Poles!
        is_sup_parent = parent_pred == IDX_SUPPORT
        if gridnet_cal is not None:
            pylon_mask = is_sup_parent & (gridnet_cal[:, 0] >= 0.55)
            out_cls[pylon_mask] = 15
            asset_type[pylon_mask] = 1
            cls_source[pylon_mask] = SRC_GRIDNET_SPT
            unresolved_sup = is_sup_parent & (~pylon_mask)
        else:
            unresolved_sup = is_sup_parent
        out_cls[unresolved_sup] = 64
        asset_type[unresolved_sup] = 0
        cls_source[unresolved_sup] = SRC_DALES_SPT

    # 6. Insulator (Class 16) strictly from optional GridNet specialist
    if gridnet_cal is not None:
        ins_mask = (parent_pred == IDX_OTHER) & (gridnet_cal[:, 3] >= 0.55)
        out_cls[ins_mask] = 16
        cls_source[ins_mask] = SRC_GRIDNET_SPT

    # Stage 5B: Confidence & JSD uncertainty abstention (never overriding validated geometry wires/towers unless severe)
    abstain_mask = (
        (final_conf < cfg.tau_abstain) | (disagreement > cfg.tau_disagree)
    ) & (~(smrf_mask & csf_mask))
    out_cls[abstain_mask] = 1
    asset_type[abstain_mask] = 0
    cls_source[abstain_mask] = SRC_ABSTAINED

    eb = DiagnosticExtraBytes(
        confidence=final_conf.astype(np.float32),
        model_disagreement=disagreement.astype(np.float32),
        asset_type=asset_type.astype(np.uint8),
        object_id=merged_object_id.astype(np.int32),
        classification_source=cls_source.astype(np.uint8),
        hag_valid=np.asarray(hag_valid, dtype=np.uint8),
        anomaly_flag=np.asarray(anomaly_flag, dtype=np.uint8),
    )
    eb.validate(n)

    unique_c, cnt_c = np.unique(out_cls, return_counts=True)
    diagnostics: dict[str, Any] = {
        "total_points": n,
        "calibration_applied": calibration_applied,
        "abstained_count": int(np.sum(out_cls == 1)),
        "mean_disagreement": float(np.mean(disagreement)) if n > 0 else 0.0,
        "class_counts": {int(c): int(cnt) for c, cnt in zip(unique_c, cnt_c)},
    }

    return HierarchicalFusionResult(
        classification=out_cls,
        extra_bytes=eb,
        parent_probs=parent_probs,
        calibration_applied=calibration_applied,
        diagnostics=diagnostics,
    )
