"""Non-destructive anomaly flagging, ground filtering, DTM/HAG, and PCA features."""

from sptinvisualizer.preprocessing.anomaly import (
    ANOMALY_CLEAN,
    ANOMALY_ELM,
    ANOMALY_SOR,
    AnomalyResult,
    compute_anomaly_flags,
)
from sptinvisualizer.preprocessing.ground import (
    AGREEMENT_BOTH,
    AGREEMENT_CSF_ONLY,
    AGREEMENT_NEITHER,
    AGREEMENT_SMRF_ONLY,
    GroundEvidenceResult,
    classify_ground_evidence,
)
from sptinvisualizer.preprocessing.hag import (
    HAG_INVALID_UNKNOWN,
    HAG_VALID_DELAUNAY,
    HAG_VALID_NEAREST_FALLBACK,
    HagResult,
    build_cached_dtm,
    compute_robust_hag,
    sample_dtm_raster,
)
from sptinvisualizer.preprocessing.pca import PcaFeaturesResult, compute_local_pca_features

__all__ = [
    "AGREEMENT_BOTH",
    "AGREEMENT_CSF_ONLY",
    "AGREEMENT_NEITHER",
    "AGREEMENT_SMRF_ONLY",
    "ANOMALY_CLEAN",
    "ANOMALY_ELM",
    "ANOMALY_SOR",
    "AnomalyResult",
    "GroundEvidenceResult",
    "HAG_INVALID_UNKNOWN",
    "HAG_VALID_DELAUNAY",
    "HAG_VALID_NEAREST_FALLBACK",
    "HagResult",
    "PcaFeaturesResult",
    "build_cached_dtm",
    "classify_ground_evidence",
    "compute_anomaly_flags",
    "compute_local_pca_features",
    "compute_robust_hag",
    "sample_dtm_raster",
]
