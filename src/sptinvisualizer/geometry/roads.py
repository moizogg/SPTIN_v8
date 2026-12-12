"""Independent child-level Road Surface (ASPRS Class 11) geometric & radiometric cues."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sptinvisualizer.preprocessing.pca import PcaFeaturesResult


@dataclass
class RoadEvidenceResult:
    """Child-level road likelihoods strictly evaluated over Terrain surface candidates."""

    road_mask: np.ndarray
    road_likelihood: np.ndarray
    diagnostics: dict[str, Any]


def compute_road_child_evidence(
    xyz: np.ndarray,
    terrain_mask: np.ndarray,
    pca: PcaFeaturesResult,
    intensity: np.ndarray,
    rgb: np.ndarray | None = None,
    *,
    gridnet_impervious_prob: np.ndarray | None = None,
) -> RoadEvidenceResult:
    """Separate paved Road Surface (ASPRS 11) from natural Ground (ASPRS 2)."""
    n = len(xyz)
    if n == 0:
        return RoadEvidenceResult(
            road_mask=np.zeros(0, dtype=bool),
            road_likelihood=np.zeros(0, dtype=np.float32),
            diagnostics={"total_points": 0, "road_points": 0},
        )

    road_score = np.zeros(n, dtype=np.float32)
    t_idx = np.flatnonzero(terrain_mask)
    if len(t_idx) == 0:
        return RoadEvidenceResult(
            road_mask=np.zeros(n, dtype=bool),
            road_likelihood=road_score,
            diagnostics={"total_points": n, "terrain_points": 0, "road_points": 0},
        )

    # 1. Surface smoothness & horizontal slope continuity
    nz_abs = np.abs(pca.normals[t_idx, 2])
    flatness = np.clip((pca.planarity[t_idx] - 0.35) / 0.55, 0.0, 1.0)
    smooth_norm = np.clip((nz_abs - 0.90) / 0.10, 0.0, 1.0)
    low_curv = np.clip(1.0 - (pca.curvature[t_idx] / 0.06), 0.0, 1.0)
    geom_score = 0.45 * flatness + 0.35 * smooth_norm + 0.20 * low_curv

    # 2. Radiometric grass/vegetation suppression via Excess Green (ExG) & neutral gray check
    if rgb is not None:
        rgb_t = np.asarray(rgb[t_idx], dtype=np.float32)
        rgb_sum = np.maximum(np.sum(rgb_t, axis=1), 1.0)
        r_n = rgb_t[:, 0] / rgb_sum
        g_n = rgb_t[:, 1] / rgb_sum
        b_n = rgb_t[:, 2] / rgb_sum
        exg = 2.0 * g_n - r_n - b_n
        # Neutral asphalt has low |ExG| and balanced channels; green grass has ExG > 0.05
        non_green = np.clip(1.0 - np.maximum(0.0, (exg - 0.02) / 0.08), 0.0, 1.0)
        color_spread = np.max(np.stack([r_n, g_n, b_n], axis=1), axis=1) - np.min(
            np.stack([r_n, g_n, b_n], axis=1), axis=1
        )
        neutral_gray = np.clip(1.0 - np.maximum(0.0, (color_spread - 0.08) / 0.20), 0.0, 1.0)
        rad_score = 0.65 * non_green + 0.35 * neutral_gray
    else:
        # Without RGB, intensity stays neutral
        _ = intensity
        rad_score = np.full(len(t_idx), 0.50, dtype=np.float32)

    combined = 0.65 * geom_score + 0.35 * rad_score
    # Gate out rough or steep terrain regardless of color
    smooth_gate = np.clip((geom_score - 0.35) / 0.35, 0.0, 1.0)
    combined *= smooth_gate
    if rgb is not None:
        # Hard-suppress strongly green grass points even when flat
        combined *= non_green

    if gridnet_impervious_prob is not None:
        imp = np.asarray(gridnet_impervious_prob[t_idx], dtype=np.float32)
        combined = 0.65 * combined + 0.35 * np.clip(imp, 0.0, 1.0)

    road_score[t_idx] = np.clip(combined, 0.0, 1.0).astype(np.float32)
    road_mask = terrain_mask & (road_score >= 0.55)

    return RoadEvidenceResult(
        road_mask=road_mask,
        road_likelihood=road_score,
        diagnostics={
            "total_points": n,
            "terrain_points": int(len(t_idx)),
            "road_points": int(np.sum(road_mask)),
        },
    )
