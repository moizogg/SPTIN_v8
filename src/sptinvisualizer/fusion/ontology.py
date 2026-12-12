"""Hierarchical internal ontology and competence masks (DALES/GridNet/Geometry)."""

from __future__ import annotations

import numpy as np

# 7 parent-level categories aligned across experts
PARENT_CLASSES: tuple[str, ...] = (
    "Terrain surface",      # 0: Ground (2) | Road (11)
    "Vegetation",           # 1: Low (3) | Med (4) | High (5)
    "Building",             # 2: Building (6)
    "Water",                # 3: Water (9)
    "Wire",                 # 4: Conductor (14) | Guard wire (13)
    "Support structure",    # 5: Tower (15) | Utility Pole (64/2) | Light Pole (64/3)
    "Insulator_Other",      # 6: Insulator (16) | Cars/Trucks/Fences -> Class 1
)

IDX_TERRAIN = 0
IDX_VEG = 1
IDX_BUILDING = 2
IDX_WATER = 3
IDX_WIRE = 4
IDX_SUPPORT = 5
IDX_OTHER = 6

# Explicit competence masks M_{m, c} in [0, 1] per MASTER_DOC §13.2
COMPETENCE_MASKS: dict[str, np.ndarray] = {
    "dales_spt": np.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32),
    "smrf_csf": np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    "gridnet_spt": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32),
    "geometry": np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32),
}


def map_dales_to_parent_probs(dales_probs: np.ndarray) -> np.ndarray:
    """Map 8-class DALES probabilities strictly to parent ontology (never splitting Ground/Pole)."""
    p = np.asarray(dales_probs, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 8:
        raise ValueError(f"Expected dales_probs shape (N, 8), got {p.shape}")

    out = np.zeros((len(p), len(PARENT_CLASSES)), dtype=np.float32)
    out[:, IDX_TERRAIN] = p[:, 0]                          # DALES Ground -> Terrain surface parent
    out[:, IDX_VEG] = p[:, 1]                              # DALES Vegetation
    out[:, IDX_BUILDING] = p[:, 7]                         # DALES Buildings
    out[:, IDX_WIRE] = p[:, 4]                             # DALES Power lines
    out[:, IDX_SUPPORT] = p[:, 6]                          # DALES Poles -> Support structure parent
    out[:, IDX_OTHER] = p[:, 2] + p[:, 3] + p[:, 5]        # Cars + Trucks + Fences
    return np.clip(out, 0.0, 1.0)


def map_gridnet_to_parent_probs(gridnet_probs: np.ndarray) -> np.ndarray:
    """Map 11-class GridNet-HD probabilities to parent ontology (specialist classes active)."""
    p = np.asarray(gridnet_probs, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 11:
        raise ValueError(f"Expected gridnet_probs shape (N, 11), got {p.shape}")

    out = np.zeros((len(p), len(PARENT_CLASSES)), dtype=np.float32)
    out[:, IDX_TERRAIN] = p[:, 7] + p[:, 8]                # Rock/soil + Impervious (masked at parent)
    out[:, IDX_VEG] = p[:, 4] + p[:, 5] + p[:, 6]          # High + Low + Herbaceous (masked at parent)
    out[:, IDX_BUILDING] = p[:, 10]                        # Building (masked at parent)
    out[:, IDX_WATER] = p[:, 9]                            # Water (masked at parent)
    out[:, IDX_WIRE] = p[:, 1] + p[:, 2]                   # Conductor + Structural cable
    out[:, IDX_SUPPORT] = p[:, 0]                          # Pylone
    out[:, IDX_OTHER] = p[:, 3]                            # Insulator
    return np.clip(out, 0.0, 1.0)


def map_smrf_csf_to_terrain_prob(smrf_mask: np.ndarray, csf_mask: np.ndarray) -> np.ndarray:
    """Convert SMRF/CSF binary masks into Terrain surface parent probability vector."""
    n = len(smrf_mask)
    out = np.zeros((n, len(PARENT_CLASSES)), dtype=np.float32)
    terrain_p = np.full(n, 0.05, dtype=np.float32)
    terrain_p[smrf_mask ^ csf_mask] = 0.55
    terrain_p[smrf_mask & csf_mask] = 0.92
    out[:, IDX_TERRAIN] = terrain_p
    return out
