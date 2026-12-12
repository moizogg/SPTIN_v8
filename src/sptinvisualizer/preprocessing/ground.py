"""PDAL SMRF (primary) + CSF (cross-check) Terrain surface parent evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sptinvisualizer.config.schema import PreprocessingConfig
from sptinvisualizer.preprocessing.anomaly import (
    build_pdal_array,
    run_pdal_stages,
    scatter_by_gpstime,
)

AGREEMENT_NEITHER = 0
AGREEMENT_SMRF_ONLY = 1
AGREEMENT_CSF_ONLY = 2
AGREEMENT_BOTH = 3


@dataclass
class GroundEvidenceResult:
    """Non-destructive SMRF/CSF terrain parent masks and disagreement diagnostics."""

    smrf_mask: np.ndarray
    csf_mask: np.ndarray
    ground_agreement: np.ndarray
    returns_mode_used: str
    diagnostics: dict[str, Any]


def classify_ground_evidence(
    xyz: np.ndarray,
    return_number: np.ndarray,
    number_of_returns: np.ndarray,
    anomaly_flag: np.ndarray,
    cfg: PreprocessingConfig,
    has_valid_returns: bool = True,
) -> GroundEvidenceResult:
    """Compute SMRF and CSF terrain masks on clean points without deleting any source points."""
    n = len(xyz)
    if n == 0:
        empty_b = np.zeros(0, dtype=bool)
        empty_u = np.zeros(0, dtype=np.uint8)
        return GroundEvidenceResult(
            smrf_mask=empty_b,
            csf_mask=empty_b.copy(),
            ground_agreement=empty_u,
            returns_mode_used=cfg.smrf_returns_default,
            diagnostics={"total_points": 0},
        )

    returns_mode = cfg.smrf_returns_default if has_valid_returns else cfg.smrf_returns_zero_fallback
    clean_idx = np.flatnonzero(anomaly_flag == 0)

    smrf_mask = np.zeros(n, dtype=bool)
    csf_mask = np.zeros(n, dtype=bool)

    if len(clean_idx) > 0:
        clean_arr = build_pdal_array(
            xyz[clean_idx],
            clean_idx,
            return_number=return_number[clean_idx],
            number_of_returns=number_of_returns[clean_idx],
        )

        # 1. Primary ground filter: PDAL filters.smrf
        smrf_out = run_pdal_stages(
            [
                {
                    "type": "filters.smrf",
                    "cell": float(cfg.smrf_cell_m),
                    "window": float(cfg.smrf_window_m),
                    "slope": float(cfg.smrf_slope),
                    "threshold": float(cfg.smrf_threshold_m),
                    "scalar": float(cfg.smrf_scalar),
                    "returns": returns_mode,
                }
            ],
            clean_arr.copy(),
        )
        smrf_cls = scatter_by_gpstime(smrf_out, "Classification", n, np.dtype(np.uint8))
        del smrf_out
        smrf_mask = smrf_cls == 2

        # 2. Secondary cross-check: PDAL filters.csf
        csf_out = run_pdal_stages(
            [
                {
                    "type": "filters.csf",
                    "resolution": float(cfg.csf_resolution_m),
                    "rigidness": int(cfg.csf_rigidness),
                    "threshold": float(cfg.csf_threshold_m),
                    "smooth": bool(cfg.csf_smooth),
                    "hdiff": float(cfg.csf_hdiff_m),
                    "returns": returns_mode,
                }
            ],
            clean_arr,
        )
        del clean_arr
        csf_cls = scatter_by_gpstime(csf_out, "Classification", n, np.dtype(np.uint8))
        del csf_out
        csf_mask = csf_cls == 2

    ground_agreement = np.zeros(n, dtype=np.uint8)
    ground_agreement[smrf_mask & ~csf_mask] = AGREEMENT_SMRF_ONLY
    ground_agreement[~smrf_mask & csf_mask] = AGREEMENT_CSF_ONLY
    ground_agreement[smrf_mask & csf_mask] = AGREEMENT_BOTH

    smrf_count = int(np.sum(smrf_mask))
    csf_count = int(np.sum(csf_mask))
    both_count = int(np.sum(ground_agreement == AGREEMENT_BOTH))
    disagree_count = int(np.sum((ground_agreement == AGREEMENT_SMRF_ONLY) | (ground_agreement == AGREEMENT_CSF_ONLY)))
    multi_ret_ground = (
        int(np.sum(smrf_mask & (return_number < number_of_returns)))
        if has_valid_returns
        else None
    )

    diagnostics: dict[str, Any] = {
        "total_points": n,
        "clean_points_fitted": int(len(clean_idx)),
        "returns_mode_used": returns_mode,
        "has_valid_returns": bool(has_valid_returns),
        "smrf_count": smrf_count,
        "smrf_fraction": float(smrf_count / n),
        "csf_count": csf_count,
        "csf_fraction": float(csf_count / n),
        "both_agree_count": both_count,
        "disagree_count": disagree_count,
        "disagree_fraction": float(disagree_count / n),
        "multi_return_smrf_ground_count": multi_ret_ground,
    }

    return GroundEvidenceResult(
        smrf_mask=smrf_mask,
        csf_mask=csf_mask,
        ground_agreement=ground_agreement,
        returns_mode_used=returns_mode,
        diagnostics=diagnostics,
    )
