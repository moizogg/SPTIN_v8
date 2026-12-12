"""Local 3D PCA dimensionality features and surface normals via PDAL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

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


def _compute_pca_ckdtree(
    xyz: np.ndarray,
    knn: int,
    chunk_size: int = 100_000,
) -> PcaFeaturesResult:
    """Fast chunked multi-threaded 3D covariance PCA matching PDAL conventions (`<=1e-6`)."""
    n = len(xyz)
    k_eff = max(3, min(int(knn), n))
    k_query = min(k_eff + 1, n)
    pts = np.asarray(xyz, dtype=np.float64)
    tree = cKDTree(pts)

    linearity = np.empty(n, dtype=np.float32)
    planarity = np.empty(n, dtype=np.float32)
    scattering = np.empty(n, dtype=np.float32)
    verticality = np.empty(n, dtype=np.float32)
    curvature = np.empty(n, dtype=np.float32)
    normals = np.empty((n, 3), dtype=np.float32)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        _, idx = tree.query(pts[start:end], k=k_query, workers=-1)
        nbrs = pts[idx]  # (B, k_query, 3)
        centered = nbrs - np.mean(nbrs, axis=1, keepdims=True)
        cov = np.einsum("bki,bkj->bij", centered, centered)

        evals, evecs = np.linalg.eigh(cov)  # ascending: e3 <= e2 <= e1
        evals = np.maximum(evals, 0.0)
        e3, e2, e1 = evals[:, 0], evals[:, 1], evals[:, 2]
        sv = np.sqrt(evals)
        s3, s2, s1 = sv[:, 0], sv[:, 1], sv[:, 2]

        s1_safe = np.maximum(s1, 1e-12)
        e_sum_safe = np.maximum(e1 + e2 + e3, 1e-12)

        lin = (s1 - s2) / s1_safe
        pla = (s2 - s3) / s1_safe
        sca = s3 / s1_safe
        curv = e3 / e_sum_safe

        # PDAL filters.covariancefeatures unary z-component verticality
        w_sv = np.sum(sv[:, None, :] * np.abs(evecs), axis=2)
        w_norm = np.maximum(np.linalg.norm(w_sv, axis=1), 1e-12)
        vert = w_sv[:, 2] / w_norm

        nrm = evecs[:, :, 0].copy()  # minor eigenvector
        flip = nrm[:, 2] < 0.0
        nrm[flip] = -nrm[flip]

        linearity[start:end] = lin.astype(np.float32)
        planarity[start:end] = pla.astype(np.float32)
        scattering[start:end] = sca.astype(np.float32)
        verticality[start:end] = vert.astype(np.float32)
        curvature[start:end] = curv.astype(np.float32)
        normals[start:end] = nrm.astype(np.float32)

    return PcaFeaturesResult(
        linearity=linearity,
        planarity=planarity,
        scattering=scattering,
        verticality=verticality,
        normals=normals,
        curvature=curvature,
    )


def compute_local_pca_features(xyz: np.ndarray, knn: int = 18) -> PcaFeaturesResult:
    """Compute covariance dimensionality features and normals (PDAL <=1M, chunked cKDTree >1M)."""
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
    if n > 1_000_000:
        return _compute_pca_ckdtree(xyz, k_eff)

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
    del arr

    f32 = np.dtype(np.float32)
    nx = scatter_by_gpstime(out, "NormalX", n, f32)
    ny = scatter_by_gpstime(out, "NormalY", n, f32)
    nz = scatter_by_gpstime(out, "NormalZ", n, f32)
    normals = np.stack([nx, ny, nz], axis=1).astype(np.float32)
    res = PcaFeaturesResult(
        linearity=scatter_by_gpstime(out, "Linearity", n, f32),
        planarity=scatter_by_gpstime(out, "Planarity", n, f32),
        scattering=scatter_by_gpstime(out, "Scattering", n, f32),
        verticality=scatter_by_gpstime(out, "Verticality", n, f32),
        normals=normals,
        curvature=scatter_by_gpstime(out, "Curvature", n, f32),
    )
    del out
    return res
