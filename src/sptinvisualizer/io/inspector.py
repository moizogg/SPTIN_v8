"""Read-only LAS/LAZ header, modality, return-quality, and coordinate audit."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import laspy
import numpy as np

from sptinvisualizer.core.hashing import sha256_file

CRS_VLR_RECORD_IDS = {2111, 2112, 34735, 34736, 34737}
PDRF_UPGRADE_PREVIEW = {0: 6, 1: 6, 2: 7, 3: 7, 4: 9, 5: 10, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10}


@dataclass
class LasAuditReport:
    """Immutable read-only audit report for an input LAS/LAZ file."""

    source_path: str
    sha256: str
    file_bytes: int
    las_version: str
    pdrf: int
    point_count: int
    scales: tuple[float, float, float]
    offsets: tuple[float, float, float]
    header_mins: tuple[float, float, float]
    header_maxs: tuple[float, float, float]
    actual_mins: tuple[float, float, float]
    actual_maxs: tuple[float, float, float]
    num_vlrs: int
    crs_vlr_present: bool
    existing_extra_dims: list[str]
    system_identifier: str
    generating_software: str
    has_rgb: bool
    has_intensity: bool
    has_nir: bool
    has_gps_time: bool
    has_waveform: bool
    zero_return_fraction: float
    has_valid_returns: bool
    legacy_class12_count: int
    intensity_quantiles: dict[str, float] | None
    rgb_quantiles: dict[str, dict[str, float]] | None
    recommended_profile_a_pdrf: int
    anomalies: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _quantiles(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {"min": 0.0, "p01": 0.0, "p50": 0.0, "p99": 0.0, "max": 0.0}
    q01, q50, q99 = np.percentile(arr, [1, 50, 99])
    return {
        "min": float(np.min(arr)),
        "p01": float(q01),
        "p50": float(q50),
        "p99": float(q99),
        "max": float(np.max(arr)),
    }


def _audit_loaded_las(path: Path, las: laspy.LasData, file_sha256: str) -> LasAuditReport:
    header = las.header
    n = len(las.points)
    pdrf = int(header.point_format.id)
    dim_names = set(las.point_format.dimension_names)

    scales = (float(header.scales[0]), float(header.scales[1]), float(header.scales[2]))
    offsets = (float(header.offsets[0]), float(header.offsets[1]), float(header.offsets[2]))
    header_mins = (float(header.mins[0]), float(header.mins[1]), float(header.mins[2]))
    header_maxs = (float(header.maxs[0]), float(header.maxs[1]), float(header.maxs[2]))

    if n > 0:
        x64 = np.asarray(las.X, dtype=np.float64) * scales[0] + offsets[0]
        y64 = np.asarray(las.Y, dtype=np.float64) * scales[1] + offsets[1]
        z64 = np.asarray(las.Z, dtype=np.float64) * scales[2] + offsets[2]
        actual_mins = (float(np.min(x64)), float(np.min(y64)), float(np.min(z64)))
        actual_maxs = (float(np.max(x64)), float(np.max(y64)), float(np.max(z64)))
    else:
        actual_mins = header_mins
        actual_maxs = header_maxs

    anomalies: list[dict[str, str]] = []
    if n > 0:
        inverted = any(hmin > hmax for hmin, hmax in zip(header_mins, header_maxs))
        mismatch = any(
            abs(hmin - amin) > 1e-3 or abs(hmax - amax) > 1e-3
            for hmin, amin, hmax, amax in zip(header_mins, actual_mins, header_maxs, actual_maxs)
        )
        if inverted:
            anomalies.append(
                {
                    "code": "UE4_SCRAMBLED_HEADER_BBOX",
                    "severity": "HIGH",
                    "detail": (
                        f"Header mins {header_mins} exceed maxs {header_maxs}; "
                        "recomputing extents from point records."
                    ),
                }
            )
        elif mismatch:
            anomalies.append(
                {
                    "code": "HEADER_BBOX_MISMATCH",
                    "severity": "MEDIUM",
                    "detail": "Header mins/maxs differ from actual point extents by > 1e-3.",
                }
            )

    crs_vlr_present = any(vlr.record_id in CRS_VLR_RECORD_IDS for vlr in header.vlrs)
    if not crs_vlr_present:
        anomalies.append(
            {
                "code": "MISSING_CRS_VLR",
                "severity": "MEDIUM",
                "detail": "No CRS GeoTIFF or OGC WKT VLR present in source header.",
            }
        )

    ret_num = np.asarray(las.return_number, dtype=np.uint8)
    num_ret = np.asarray(las.number_of_returns, dtype=np.uint8)
    zero_ret_frac = float(np.mean((ret_num == 0) | (num_ret == 0))) if n > 0 else 0.0
    has_valid_returns = zero_ret_frac < 0.99 if n > 0 else True
    if n > 0 and zero_ret_frac >= 0.99:
        anomalies.append(
            {
                "code": "ALL_ZERO_RETURN_NUMBERS",
                "severity": "HIGH",
                "detail": (
                    f"{zero_ret_frac * 100:.2f}% of points have ReturnNumber==0 or "
                    "NumberOfReturns==0; SMRF must fall back to returns='all'."
                ),
            }
        )

    cls_arr = np.asarray(las.classification, dtype=np.uint8)
    if pdrf <= 5:
        cls_arr = cls_arr & 0x1F
    legacy_class12_count = int(np.sum(cls_arr == 12)) if pdrf <= 5 else 0

    has_rgb = {"red", "green", "blue"}.issubset(dim_names)
    has_intensity = "intensity" in dim_names
    has_nir = "nir" in dim_names
    has_gps_time = "gps_time" in dim_names
    has_waveform = "wavepacket_index" in dim_names

    intensity_q = _quantiles(np.asarray(las.intensity)) if has_intensity else None
    rgb_q = (
        {
            "red": _quantiles(np.asarray(las.red)),
            "green": _quantiles(np.asarray(las.green)),
            "blue": _quantiles(np.asarray(las.blue)),
        }
        if has_rgb
        else None
    )

    existing_extra = [d.name for d in las.point_format.extra_dimensions]
    sys_id = str(getattr(header, "system_identifier", "")).rstrip("\x00").strip()
    gen_sw = str(getattr(header, "generating_software", "")).rstrip("\x00").strip()

    return LasAuditReport(
        source_path=str(path),
        sha256=file_sha256,
        file_bytes=path.stat().st_size,
        las_version=str(header.version),
        pdrf=pdrf,
        point_count=n,
        scales=scales,
        offsets=offsets,
        header_mins=header_mins,
        header_maxs=header_maxs,
        actual_mins=actual_mins,
        actual_maxs=actual_maxs,
        num_vlrs=len(header.vlrs),
        crs_vlr_present=crs_vlr_present,
        existing_extra_dims=existing_extra,
        system_identifier=sys_id,
        generating_software=gen_sw,
        has_rgb=has_rgb,
        has_intensity=has_intensity,
        has_nir=has_nir,
        has_gps_time=has_gps_time,
        has_waveform=has_waveform,
        zero_return_fraction=zero_ret_frac,
        has_valid_returns=has_valid_returns,
        legacy_class12_count=legacy_class12_count,
        intensity_quantiles=intensity_q,
        rgb_quantiles=rgb_q,
        recommended_profile_a_pdrf=PDRF_UPGRADE_PREVIEW[pdrf],
        anomalies=anomalies,
    )


def inspect_las(path: str | Path) -> LasAuditReport:
    """Perform a strictly read-only audit of a LAS/LAZ file."""
    src_path = Path(path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Input LAS/LAZ file not found: {src_path}")
    file_sha = sha256_file(src_path)
    las = laspy.read(src_path)
    return _audit_loaded_las(src_path, las, file_sha)


def load_source_las(
    path: str | Path,
) -> tuple[laspy.LasData, np.ndarray, LasAuditReport]:
    """Read-only load returning (las, orig_idx [0..N-1], LasAuditReport)."""
    src_path = Path(path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Input LAS/LAZ file not found: {src_path}")
    file_sha = sha256_file(src_path)
    las = laspy.read(src_path)
    audit = _audit_loaded_las(src_path, las, file_sha)
    orig_idx = np.arange(len(las.points), dtype=np.int64)
    return las, orig_idx, audit
