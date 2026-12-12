"""Shared PDAL structured-array helpers and non-destructive ELM/SOR anomaly flagging."""

from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
import pdal
from scipy.spatial import cKDTree

from sptinvisualizer.config.schema import PreprocessingConfig

ANOMALY_CLEAN = 0
ANOMALY_ELM = 1
ANOMALY_SOR = 2


@dataclass
class AnomalyResult:
    """Non-destructive outlier/ELM bitmask aligned 1-to-1 with original point indices."""

    anomaly_flag: np.ndarray
    elm_count: int
    sor_count: int
    total_flagged: int


def build_pdal_array(
    xyz: np.ndarray,
    orig_idx: np.ndarray,
    *,
    classification: np.ndarray | None = None,
    return_number: np.ndarray | None = None,
    number_of_returns: np.ndarray | None = None,
) -> np.ndarray:
    """Create a transient PDAL structured array carrying exact orig_idx in GpsTime."""
    n = len(xyz)
    dtype = [
        ("X", "f8"),
        ("Y", "f8"),
        ("Z", "f8"),
        ("ReturnNumber", "u1"),
        ("NumberOfReturns", "u1"),
        ("Classification", "u1"),
        ("GpsTime", "f8"),
    ]
    arr = np.zeros(n, dtype=dtype)
    if n == 0:
        return arr
    arr["X"] = xyz[:, 0]
    arr["Y"] = xyz[:, 1]
    arr["Z"] = xyz[:, 2]
    arr["GpsTime"] = orig_idx.astype(np.float64)
    if classification is not None:
        arr["Classification"] = classification.astype(np.uint8)
    if return_number is not None:
        arr["ReturnNumber"] = return_number.astype(np.uint8)
    if number_of_returns is not None:
        arr["NumberOfReturns"] = number_of_returns.astype(np.uint8)
    return arr


def run_pdal_stages(stages: list[dict], arr: np.ndarray) -> np.ndarray:
    """Execute an in-memory PDAL pipeline and return the resulting structured array."""
    pipe = pdal.Pipeline(json.dumps(stages), arrays=[arr])
    pipe.execute()
    if not pipe.arrays:
        raise RuntimeError(f"PDAL pipeline returned no point arrays: {stages}")
    return pipe.arrays[0]


def scatter_by_gpstime(out_arr: np.ndarray, field: str, n_total: int, dtype: np.dtype) -> np.ndarray:
    """Scatter a PDAL output dimension back to original point indices via GpsTime."""
    res = np.zeros(n_total, dtype=dtype)
    if len(out_arr) == 0:
        return res
    idx = np.rint(out_arr["GpsTime"]).astype(np.int64)
    res[idx] = out_arr[field].astype(dtype)
    return res


def _compute_sor_mask_ckdtree(
    xyz: np.ndarray,
    mean_k: int,
    multiplier: float,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Fast chunked multi-threaded Statistical Outlier Removal mask using scipy cKDTree."""
    n = len(xyz)
    if n < 3:
        return np.zeros(n, dtype=bool)
    k_eff = min(int(mean_k) + 1, n)
    if k_eff <= 1:
        return np.zeros(n, dtype=bool)

    pts = np.asarray(xyz, dtype=np.float64)
    tree = cKDTree(pts)
    mean_dists = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dists, _ = tree.query(pts[start:end], k=k_eff, workers=-1)
        mean_dists[start:end] = np.mean(dists[:, 1:], axis=1)

    global_mean = float(np.mean(mean_dists))
    global_std = float(np.std(mean_dists))
    return mean_dists > (global_mean + float(multiplier) * global_std)


def compute_anomaly_flags(xyz: np.ndarray, cfg: PreprocessingConfig) -> AnomalyResult:
    """Run PDAL filters.elm and SOR non-destructively to flag anomalies."""
    n = len(xyz)
    if n == 0:
        empty = np.zeros(0, dtype=np.uint8)
        return AnomalyResult(anomaly_flag=empty, elm_count=0, sor_count=0, total_flagged=0)

    orig_idx = np.arange(n, dtype=np.int64)
    base_arr = build_pdal_array(xyz, orig_idx)

    # 1. Extended Local Minimum (ELM) low-outlier flagging
    elm_out = run_pdal_stages(
        [
            {
                "type": "filters.elm",
                "cell": float(cfg.elm_cell_m),
                "class": int(cfg.elm_class),
                "threshold": float(cfg.elm_threshold_m),
            }
        ],
        base_arr.copy(),
    )
    elm_cls = scatter_by_gpstime(elm_out, "Classification", n, np.dtype(np.uint8))
    del elm_out
    elm_mask = elm_cls == int(cfg.elm_class)

    # 2. Statistical Outlier Removal (SOR): use PDAL up to 1M pts, chunked multi-threaded cKDTree above 1M
    if n <= 1_000_000:
        sor_out = run_pdal_stages(
            [
                {
                    "type": "filters.outlier",
                    "method": "statistical",
                    "mean_k": int(cfg.sor_mean_k),
                    "multiplier": float(cfg.sor_multiplier),
                    "class": int(cfg.elm_class),
                }
            ],
            base_arr,
        )
        del base_arr
        sor_cls = scatter_by_gpstime(sor_out, "Classification", n, np.dtype(np.uint8))
        del sor_out
        sor_mask = sor_cls == int(cfg.elm_class)
    else:
        del base_arr
        sor_mask = _compute_sor_mask_ckdtree(
            xyz,
            mean_k=int(cfg.sor_mean_k),
            multiplier=float(cfg.sor_multiplier),
        )

    anomaly_flag = np.zeros(n, dtype=np.uint8)
    anomaly_flag[elm_mask] |= ANOMALY_ELM
    anomaly_flag[sor_mask] |= ANOMALY_SOR

    return AnomalyResult(
        anomaly_flag=anomaly_flag,
        elm_count=int(np.sum(elm_mask)),
        sor_count=int(np.sum(sor_mask)),
        total_flagged=int(np.sum(anomaly_flag != 0)),
    )
