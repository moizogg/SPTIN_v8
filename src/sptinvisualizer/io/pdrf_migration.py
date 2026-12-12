"""Complete ASPRS LAS 1.4 PDRF 0-5 -> 6-10 migration (Profile A) and legacy Profile B."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import laspy
from laspy.vlrs.vlrlist import VLRList
import numpy as np

from sptinvisualizer.io.extra_bytes import (
    PROFILE_B_EXTENDED_CLASS_DIM,
    DiagnosticExtraBytes,
    attach_diagnostic_extra_bytes,
    ensure_extra_dims,
)

PDRF_UPGRADE_MAP: dict[int, int] = {
    0: 6,
    1: 6,
    2: 7,
    3: 7,
    4: 9,
    5: 10,
    6: 6,
    7: 7,
    8: 8,
    9: 9,
    10: 10,
}

SCAN_ANGLE_STEP_DEG = 0.006
LEGACY_SAFE_MAX_CLASS = 31


@dataclass
class MigrationProvenance:
    """Explicit record of preserved vs. transformed/initialized LAS fields."""

    profile: str
    source_las_version: str
    source_pdrf: int
    target_las_version: str
    target_pdrf: int
    converted_pdrf: bool
    gps_time_synthesized: bool
    scanner_channel_initialized: bool
    scan_angle_scaled: bool
    legacy_class12_migrated_to_overlap_count: int
    nir_slot_zero_initialized_by_pdrf10_spec: bool
    header_bbox_repaired: bool
    waveform_vlrs_preserved: int
    waveform_evlrs_preserved: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clone_vlr(vlr: laspy.VLR) -> laspy.VLR:
    return laspy.VLR(
        user_id=vlr.user_id,
        record_id=vlr.record_id,
        description=vlr.description,
        record_data=vlr.record_data_bytes(),
    )


def _copy_non_extra_vlrs(src_header: laspy.LasHeader, dst_header: laspy.LasHeader) -> int:
    waveform_vlr_count = 0
    for vlr in src_header.vlrs:
        # Skip ExtraBytes VLR (ID 4, LASF_Spec); recreated cleanly via add_extra_dims
        if vlr.user_id == "LASF_Spec" and vlr.record_id == 4:
            continue
        dst_header.vlrs.append(_clone_vlr(vlr))
        if vlr.user_id == "LASF_Spec" and 100 <= vlr.record_id <= 355:
            waveform_vlr_count += 1
    return waveform_vlr_count


def _copy_evlrs(src_header: laspy.LasHeader, dst_header: laspy.LasHeader) -> int:
    src_evlrs = getattr(src_header, "evlrs", None)
    if not src_evlrs:
        return 0
    cloned = VLRList([_clone_vlr(ev) for ev in src_evlrs])
    dst_header.evlrs = cloned
    return sum(1 for ev in cloned if ev.user_id == "LASF_Spec" and ev.record_id == 65535)


def _copy_source_extra_dims(src: laspy.LasData, dst: laspy.LasData) -> None:
    dims = [
        (d.name, np.dtype(d.dtype), getattr(d, "description", "") or "")
        for d in src.point_format.extra_dimensions
    ]
    if dims:
        ensure_extra_dims(dst, dims)
        for name, _, _ in dims:
            setattr(dst, name, np.array(getattr(src, name), copy=True))


def _header_bbox_was_invalid(header: laspy.LasHeader) -> bool:
    return any(mn > mx for mn, mx in zip(header.mins, header.maxs))


def _map_to_legacy_safe_class(cls_8bit: np.ndarray) -> np.ndarray:
    """Map extended LAS 1.4 codes to legacy 5-bit safe classes (0-31, never emitting 12)."""
    safe = cls_8bit.copy()
    mask_extended = (safe > LEGACY_SAFE_MAX_CLASS) | (safe == 12)
    safe[mask_extended] = 1
    return safe.astype(np.uint8)


def build_output_las(
    src: laspy.LasData,
    new_classification: np.ndarray,
    extra_bytes: DiagnosticExtraBytes | None = None,
    profile: str = "A",
) -> tuple[laspy.LasData, MigrationProvenance]:
    """Construct a point-preserving output LasData according to Profile A or Profile B."""
    if profile not in {"A", "B"}:
        raise ValueError(f"Unsupported export profile: {profile!r}. Expected 'A' or 'B'.")

    n = len(src.points)
    cls_arr = np.asarray(new_classification, dtype=np.uint8)
    if cls_arr.shape != (n,):
        raise ValueError(
            f"new_classification shape mismatch: expected ({n},), got {cls_arr.shape}"
        )

    src_pdrf = int(src.header.point_format.id)
    src_ver = str(src.header.version)
    bbox_was_invalid = _header_bbox_was_invalid(src.header)

    if profile == "A" and np.any(cls_arr == 12):
        raise ValueError(
            "LAS 1.4 Profile A forbids assigning Reserved Class 12; use overlap flag instead."
        )

    # Case 1: Source already PDRF 6-10, OR Profile B strict zero-conversion legacy
    if (src_pdrf >= 6) or (profile == "B"):
        out_header = laspy.LasHeader(point_format=src_pdrf, version=src_ver)
        out_header.scales = np.array(src.header.scales, dtype=np.float64, copy=True)
        out_header.offsets = np.array(src.header.offsets, dtype=np.float64, copy=True)
        out_header.system_identifier = src.header.system_identifier
        out_header.generating_software = "SPTinVisualizer_v8"

        wf_vlrs = _copy_non_extra_vlrs(src.header, out_header)
        wf_evlrs = _copy_evlrs(src.header, out_header)

        out = laspy.LasData(out_header)
        src_extra_dims = [
            (d.name, np.dtype(d.dtype), getattr(d, "description", "") or "")
            for d in src.point_format.extra_dimensions
        ]
        if src_extra_dims:
            ensure_extra_dims(out, src_extra_dims)
        # Preserve raw point record bytes identically (including source Extra Bytes)
        out.points = src.points.copy()

        if src_pdrf >= 6:
            out.classification = cls_arr
        else:
            # Profile B on legacy PDRF 0-5: keep legacy flags & write legacy-safe codes + extended_class
            out.classification = _map_to_legacy_safe_class(cls_arr)
            ensure_extra_dims(out, [PROFILE_B_EXTENDED_CLASS_DIM])
            out.extended_class = cls_arr

        if extra_bytes is not None:
            attach_diagnostic_extra_bytes(out, extra_bytes)

        out.update_header()
        prov = MigrationProvenance(
            profile=profile,
            source_las_version=src_ver,
            source_pdrf=src_pdrf,
            target_las_version=str(out.header.version),
            target_pdrf=src_pdrf,
            converted_pdrf=False,
            gps_time_synthesized=False,
            scanner_channel_initialized=False,
            scan_angle_scaled=False,
            legacy_class12_migrated_to_overlap_count=0,
            nir_slot_zero_initialized_by_pdrf10_spec=False,
            header_bbox_repaired=bbox_was_invalid,
            waveform_vlrs_preserved=wf_vlrs,
            waveform_evlrs_preserved=wf_evlrs,
        )
        return out, prov

    # Case 2A: Profile A migration from legacy PDRF 0-5 -> LAS 1.4 PDRF 6-10
    target_pdrf = PDRF_UPGRADE_MAP[src_pdrf]
    out_header = laspy.LasHeader(point_format=target_pdrf, version="1.4")
    out_header.scales = np.array(src.header.scales, dtype=np.float64, copy=True)
    out_header.offsets = np.array(src.header.offsets, dtype=np.float64, copy=True)
    out_header.system_identifier = src.header.system_identifier
    out_header.generating_software = "SPTinVisualizer_v8"

    wf_vlrs = _copy_non_extra_vlrs(src.header, out_header)
    wf_evlrs = _copy_evlrs(src.header, out_header)

    out = laspy.LasData(out_header)
    out.points = laspy.ScaleAwarePointRecord.zeros(n, header=out_header)

    # Bit-exact preserved coordinates and source fields (never float32 round-tripped)
    out.X = np.array(src.X, dtype=np.int32, copy=True)
    out.Y = np.array(src.Y, dtype=np.int32, copy=True)
    out.Z = np.array(src.Z, dtype=np.int32, copy=True)
    out.intensity = np.array(src.intensity, dtype=np.uint16, copy=True)
    out.point_source_id = np.array(src.point_source_id, dtype=np.uint16, copy=True)
    out.user_data = np.array(src.user_data, dtype=np.uint8, copy=True)

    src_dims = set(src.point_format.dimension_names)
    if {"red", "green", "blue"}.issubset(src_dims):
        out.red = np.array(src.red, dtype=np.uint16, copy=True)
        out.green = np.array(src.green, dtype=np.uint16, copy=True)
        out.blue = np.array(src.blue, dtype=np.uint16, copy=True)

    # Audited flag & return migrations
    out.return_number = np.array(src.return_number, dtype=np.uint8, copy=True)
    out.number_of_returns = np.array(src.number_of_returns, dtype=np.uint8, copy=True)
    out.scan_direction_flag = np.array(src.scan_direction_flag, copy=True)
    out.edge_of_flight_line = np.array(src.edge_of_flight_line, copy=True)

    out.synthetic = np.array(src.synthetic, copy=True)
    out.key_point = np.array(src.key_point, copy=True)
    out.withheld = np.array(src.withheld, copy=True)

    legacy_cls = np.asarray(src.classification, dtype=np.uint8) & 0x1F
    overlap_mask = legacy_cls == 12
    out.overlap = overlap_mask
    class12_count = int(np.sum(overlap_mask))

    # Scan angle rank (1 deg) -> scan_angle (0.006 deg integer units)
    src_angle_deg = np.asarray(src.scan_angle_rank, dtype=np.float64)
    out.scan_angle = np.rint(src_angle_deg / SCAN_ANGLE_STEP_DEG).astype(np.int16)

    # GPS time policy
    if "gps_time" in src_dims:
        out.gps_time = np.array(src.gps_time, dtype=np.float64, copy=True)
        gps_synthesized = False
    else:
        out.gps_time = np.zeros(n, dtype=np.float64)
        gps_synthesized = True

    # Newly initialized scanner_channel
    out.scanner_channel = np.zeros(n, dtype=np.uint8)

    # Waveform preservation for PDRF 4/5 -> 9/10
    if "wavepacket_index" in src_dims:
        for wf_field in (
            "wavepacket_index",
            "wavepacket_offset",
            "wavepacket_size",
            "return_point_wave_location",
            "x_t",
            "y_t",
            "z_t",
        ):
            setattr(out, wf_field, np.array(getattr(src, wf_field), copy=True))

    # PDRF 5 -> 10 includes mandatory NIR slot in LAS 1.4 record layout
    nir_slot_zero = target_pdrf == 10 and "nir" not in src_dims
    if nir_slot_zero:
        out.nir = np.zeros(n, dtype=np.uint16)

    # Write final 8-bit classification & copy existing source Extra Bytes + new diagnostic Extra Bytes
    out.classification = cls_arr
    _copy_source_extra_dims(src, out)
    if extra_bytes is not None:
        attach_diagnostic_extra_bytes(out, extra_bytes)

    out.update_header()
    prov = MigrationProvenance(
        profile="A",
        source_las_version=src_ver,
        source_pdrf=src_pdrf,
        target_las_version="1.4",
        target_pdrf=target_pdrf,
        converted_pdrf=True,
        gps_time_synthesized=gps_synthesized,
        scanner_channel_initialized=True,
        scan_angle_scaled=True,
        legacy_class12_migrated_to_overlap_count=class12_count,
        nir_slot_zero_initialized_by_pdrf10_spec=nir_slot_zero,
        header_bbox_repaired=bbox_was_invalid,
        waveform_vlrs_preserved=wf_vlrs,
        waveform_evlrs_preserved=wf_evlrs,
    )
    return out, prov
