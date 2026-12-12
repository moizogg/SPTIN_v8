"""Hierarchical ontology-first calibration, pooling, and JSD fusion."""

from sptinvisualizer.fusion.calibration import TemperatureScaler, compute_ece
from sptinvisualizer.fusion.jsd import ontology_aligned_jsd
from sptinvisualizer.fusion.ontology import (
    COMPETENCE_MASKS,
    IDX_BUILDING,
    IDX_OTHER,
    IDX_SUPPORT,
    IDX_TERRAIN,
    IDX_VEG,
    IDX_WATER,
    IDX_WIRE,
    PARENT_CLASSES,
    map_dales_to_parent_probs,
    map_gridnet_to_parent_probs,
    map_smrf_csf_to_terrain_prob,
)
from sptinvisualizer.fusion.resolver import HierarchicalFusionResult, resolve_hierarchical_fusion

__all__ = [
    "COMPETENCE_MASKS",
    "HierarchicalFusionResult",
    "IDX_BUILDING",
    "IDX_OTHER",
    "IDX_SUPPORT",
    "IDX_TERRAIN",
    "IDX_VEG",
    "IDX_WATER",
    "IDX_WIRE",
    "PARENT_CLASSES",
    "TemperatureScaler",
    "compute_ece",
    "map_dales_to_parent_probs",
    "map_gridnet_to_parent_probs",
    "map_smrf_csf_to_terrain_prob",
    "ontology_aligned_jsd",
    "resolve_hierarchical_fusion",
]
