"""Local 3D PCA dimensionality features and surface normals via PDAL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sptinvisualizer.preprocessing.anomaly import (
    build_pdal_array,
    run_pdal_stages,
    scatter_by_gpstime,
)


@dataclass
class PcaFeaturesResult:
    """Local 3D PCA descriptors and normals aligned 1-to-1 with original point indices."""

    linearity: np.ndarray
    planarity: np.ndarray
    scattering: np.ndarray
    verticality: np.ndarray
    normals: np.ndarray
    curvature: np.ndarray


def compute_local_pca_features(xyz: np.ndarray, knn: int = 18) -> PcaFeaturesResult:
    """Compute PDAL covariance dimensionality features and surface normals."""
    n = len(xyz)
    if n == 0:
        empty1 = np.zeros(0, dtype=np.float32)
        return PcaFeaturesResult(
            linearity=empty1,
            planarity=empty1.copy(),
            scattering=empty1.copy(),
            verticality=empty1.copy(),
            normals=np.zeros((0, 3), dtype=np.float32),
            curvature=empty1.copy(),
        )

    k_eff = max(3, min(int(knn), n))
    orig_idx = np.arange(n, dtype=np.int64)
    arr = build_pdal_array(xyz, orig_idx)

    out = run_pdal_stages(
        [
            {
                "type": "filters.covariancefeatures",
                "knn": k_eff,
                "feature_set": "dimensionality",
            },
            {
                "type": "filters.normal",
                "knn": k_eff,
            },
        ],
        arr,
    )

    f32 = np.dtype(np.float32)
    nx = scatter_by_gpstime(out, "NormalX", n, f32)
    ny = scatter_by_gpstime(out, "NormalY", n, f32)
    nz = scatter_by_gpstime(out, "NormalZ", n, f32)
    normals = np.stack([nx, ny, nz], axis=1).astype(np.float32)

    return PcaFeaturesResult(
        linearity=scatter_by_gpstime(out, "Linearity", n, f32),
        planarity=scatter_by_gpstime(out, "Planarity", n, f32),
        scattering=scatter_by_gpstime(out, "Scattering", n, f32),
        verticality=scatter_by_gpstime(out, "Verticality", n, f32),
        normals=normals,
        curvature=scatter_by_gpstime(out, "Curvature", n, f32),
    )
