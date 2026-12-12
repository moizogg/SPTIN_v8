"""Gate-6 point-preservation and LAS 1.4 conversion verification suite."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import laspy
import numpy as np

from sptinvisualizer.io.extra_bytes import CC_MAX_SAFE_INT, DIAGNOSTIC_EXTRA_DIMS
from sptinvisualizer.io.pdrf_migration import MigrationProvenance, SCAN_ANGLE_STEP_DEG


class PreservationError(RuntimeError):
    """Raised when an exported LAS/LAZ fails bit-exact preservation or migration checks."""


@dataclass
class PreservationReport:
    """Detailed verification report after reopening an exported LAS/LAZ."""

    source_path: str
    output_path: str
    passed: bool
    point_count: int
    bit_exact_checks: dict[str, bool] = field(default_factory=dict)
    migration_checks: dict[str, bool] = field(default_factory=dict)
    extra_bytes_checks: dict[str, bool] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _vlr_tuples(header: laspy.LasHeader, *, exclude_extra_bytes: bool) -> list[tuple[str, int, bytes]]:
    out = []
    for v in header.vlrs:
        if exclude_extra_bytes and v.user_id == "LASF_Spec" and v.record_id == 4:
            continue
        out.append((v.user_id, int(v.record_id), v.record_data_bytes()))
    return out


def _evlr_tuples(header: laspy.LasHeader) -> list[tuple[str, int, bytes]]:
    evlrs = getattr(header, "evlrs", None)
    if not evlrs:
        return []
    return [(v.user_id, int(v.record_id), v.record_data_bytes()) for v in evlrs]


def verify_las_preservation(
    src_path: str | Path,
    out_path: str | Path,
    provenance: MigrationProvenance,
    expected_classification: np.ndarray | None = None,
    expect_extra_bytes: bool = True,
) -> PreservationReport:
    """Reopen src and out LAS/LAZ files and verify all Gate-6 preservation & conversion rules."""
    src = laspy.read(Path(src_path))
    out = laspy.read(Path(out_path))

    bit_checks: dict[str, bool] = {}
    mig_checks: dict[str, bool] = {}
    eb_checks: dict[str, bool] = {}
    failures: list[str] = []

    def check(bucket: dict[str, bool], name: str, cond: bool, msg: str) -> None:
        ok = bool(cond)
        bucket[name] = ok
        if not ok:
            failures.append(f"{name}: {msg}")

    n_src = len(src.points)
    n_out = len(out.points)
    check(bit_checks, "point_count", n_src == n_out, f"src={n_src} != out={n_out}")

    if n_src != n_out:
        raise PreservationError(f"Point count mismatch: src={n_src}, out={n_out}")

    # Group 1: Bit-exact preserved fields
    check(bit_checks, "X_int32", np.array_equal(src.X, out.X), "X int32 mismatch")
    check(bit_checks, "Y_int32", np.array_equal(src.Y, out.Y), "Y int32 mismatch")
    check(bit_checks, "Z_int32", np.array_equal(src.Z, out.Z), "Z int32 mismatch")
    check(
        bit_checks,
        "scales",
        np.array_equal(src.header.scales, out.header.scales),
        f"scales mismatch: {src.header.scales} != {out.header.scales}",
    )
    check(
        bit_checks,
        "offsets",
        np.array_equal(src.header.offsets, out.header.offsets),
        f"offsets mismatch: {src.header.offsets} != {out.header.offsets}",
    )
    check(bit_checks, "intensity", np.array_equal(src.intensity, out.intensity), "intensity mismatch")
    check(
        bit_checks,
        "point_source_id",
        np.array_equal(src.point_source_id, out.point_source_id),
        "point_source_id mismatch",
    )
    check(bit_checks, "user_data", np.array_equal(src.user_data, out.user_data), "user_data mismatch")

    src_dims = set(src.point_format.dimension_names)
    out_dims = set(out.point_format.dimension_names)
    if {"red", "green", "blue"}.issubset(src_dims):
        check(bit_checks, "red", np.array_equal(src.red, out.red), "red mismatch")
        check(bit_checks, "green", np.array_equal(src.green, out.green), "green mismatch")
        check(bit_checks, "blue", np.array_equal(src.blue, out.blue), "blue mismatch")

    # Existing source Extra Bytes
    for ed in src.point_format.extra_dimensions:
        check(
            bit_checks,
            f"src_extra_{ed.name}",
            hasattr(out, ed.name) and np.array_equal(getattr(src, ed.name), getattr(out, ed.name)),
            f"source Extra Byte '{ed.name}' not preserved bit-exact",
        )

    # Non-ExtraBytes VLRs and EVLRs
    check(
        bit_checks,
        "vlrs_preserved",
        _vlr_tuples(src.header, exclude_extra_bytes=True)
        == _vlr_tuples(out.header, exclude_extra_bytes=True),
        "non-ExtraBytes VLRs altered",
    )
    check(
        bit_checks,
        "evlrs_preserved",
        _evlr_tuples(src.header) == _evlr_tuples(out.header),
        "EVLRs altered",
    )

    # Output header bounding box validity
    if n_out > 0:
        bbox_valid = all(mn <= mx for mn, mx in zip(out.header.mins, out.header.maxs))
        check(bit_checks, "output_header_bbox_valid", bbox_valid, "output header mins > maxs")

    # Group 2: Audited transformed / initialized fields
    src_pdrf = int(src.header.point_format.id)
    out_pdrf = int(out.header.point_format.id)

    if provenance.converted_pdrf:
        check(mig_checks, "las_version_14", str(out.header.version) == "1.4", "expected LAS 1.4")
        check(mig_checks, "pdrf_extended", out_pdrf >= 6, f"expected PDRF>=6, got {out_pdrf}")
        check(
            mig_checks,
            "synthetic_flag",
            np.array_equal(src.synthetic, out.synthetic),
            "synthetic flag mismatch",
        )
        check(
            mig_checks,
            "key_point_flag",
            np.array_equal(src.key_point, out.key_point),
            "key_point flag mismatch",
        )
        check(
            mig_checks,
            "withheld_flag",
            np.array_equal(src.withheld, out.withheld),
            "withheld flag mismatch",
        )
        legacy_cls = np.asarray(src.classification, dtype=np.uint8) & 0x1F
        check(
            mig_checks,
            "class12_to_overlap_flag",
            np.array_equal(out.overlap, legacy_cls == 12),
            "legacy Class 12 not migrated 1-to-1 to overlap flag",
        )
        check(
            mig_checks,
            "no_reserved_class12_emitted",
            not np.any(np.asarray(out.classification) == 12),
            "Reserved Class 12 emitted in LAS 1.4 output",
        )
        check(
            mig_checks,
            "scan_direction_flag",
            np.array_equal(src.scan_direction_flag, out.scan_direction_flag),
            "scan_direction_flag mismatch",
        )
        check(
            mig_checks,
            "edge_of_flight_line",
            np.array_equal(src.edge_of_flight_line, out.edge_of_flight_line),
            "edge_of_flight_line mismatch",
        )
        check(
            mig_checks,
            "return_number",
            np.array_equal(src.return_number, out.return_number),
            "return_number mismatch",
        )
        check(
            mig_checks,
            "number_of_returns",
            np.array_equal(src.number_of_returns, out.number_of_returns),
            "number_of_returns mismatch",
        )
        if n_out > 0:
            max_ang_err = float(
                np.max(
                    np.abs(
                        np.asarray(out.scan_angle, dtype=np.float64) * SCAN_ANGLE_STEP_DEG
                        - np.asarray(src.scan_angle_rank, dtype=np.float64)
                    )
                )
            )
            check(
                mig_checks,
                "scan_angle_tolerance",
                max_ang_err <= SCAN_ANGLE_STEP_DEG + 1e-9,
                f"scan angle error {max_ang_err} > {SCAN_ANGLE_STEP_DEG}",
            )
        if "gps_time" in src_dims:
            check(
                mig_checks,
                "gps_time_preserved",
                np.array_equal(src.gps_time, out.gps_time) and not provenance.gps_time_synthesized,
                "gps_time mismatch or false synthesized flag",
            )
        else:
            check(
                mig_checks,
                "gps_time_synthesized",
                np.all(np.asarray(out.gps_time) == 0.0) and provenance.gps_time_synthesized,
                "missing gps_time not zeroed with gps_time_synthesized=True",
            )
        check(
            mig_checks,
            "scanner_channel_init",
            np.all(np.asarray(out.scanner_channel) == 0) and provenance.scanner_channel_initialized,
            "scanner_channel not initialized to 0",
        )
        if "wavepacket_index" in src_dims:
            for wf in (
                "wavepacket_index",
                "wavepacket_offset",
                "wavepacket_size",
                "return_point_wave_location",
                "x_t",
                "y_t",
                "z_t",
            ):
                check(
                    mig_checks,
                    f"waveform_{wf}",
                    wf in out_dims and np.array_equal(getattr(src, wf), getattr(out, wf)),
                    f"waveform field '{wf}' mismatch",
                )
    else:
        # Zero-conversion (already PDRF 6-10 or Profile B)
        check(mig_checks, "pdrf_unchanged", src_pdrf == out_pdrf, f"PDRF changed {src_pdrf}->{out_pdrf}")
        check(
            mig_checks,
            "scan_direction_flag",
            np.array_equal(src.scan_direction_flag, out.scan_direction_flag),
            "scan_direction_flag changed",
        )
        check(
            mig_checks,
            "edge_of_flight_line",
            np.array_equal(src.edge_of_flight_line, out.edge_of_flight_line),
            "edge_of_flight_line changed",
        )
        check(
            mig_checks,
            "return_number",
            np.array_equal(src.return_number, out.return_number),
            "return_number changed",
        )
        check(
            mig_checks,
            "number_of_returns",
            np.array_equal(src.number_of_returns, out.number_of_returns),
            "number_of_returns changed",
        )
        if "gps_time" in src_dims:
            check(
                mig_checks,
                "gps_time_preserved",
                np.array_equal(src.gps_time, out.gps_time),
                "gps_time changed",
            )

    if expected_classification is not None:
        exp = np.asarray(expected_classification, dtype=np.uint8)
        if provenance.profile == "B" and src_pdrf <= 5:
            check(
                mig_checks,
                "profile_b_extended_class",
                "extended_class" in out_dims and np.array_equal(out.extended_class, exp),
                "Profile B extended_class mismatch",
            )
            check(
                mig_checks,
                "profile_b_legacy_5bit_safe",
                np.all(np.asarray(out.classification) <= 31)
                and not np.any(np.asarray(out.classification) == 12),
                "Profile B wrote unsafe >31 or Class 12 code to 5-bit slot",
            )
        else:
            check(
                mig_checks,
                "classification_matches",
                np.array_equal(out.classification, exp),
                "output classification mismatch",
            )

    # Group 3: Extra Bytes & CloudCompare safety
    if expect_extra_bytes:
        extra_map = {d.name: np.dtype(d.dtype) for d in out.point_format.extra_dimensions}
        for name, dtype, _ in DIAGNOSTIC_EXTRA_DIMS:
            check(
                eb_checks,
                f"extra_dim_{name}",
                name in extra_map and extra_map[name] == dtype,
                f"Extra Byte '{name}' missing or wrong dtype (got {extra_map.get(name)})",
            )
        if "object_id" in extra_map and n_out > 0:
            check(
                eb_checks,
                "object_id_cc_safe",
                int(np.max(np.abs(out.object_id))) < CC_MAX_SAFE_INT,
                "object_id exceeds CloudCompare float32-safe integer bound (< 2^24)",
            )

    report = PreservationReport(
        source_path=str(src_path),
        output_path=str(out_path),
        passed=(len(failures) == 0),
        point_count=n_out,
        bit_exact_checks=bit_checks,
        migration_checks=mig_checks,
        extra_bytes_checks=eb_checks,
        failures=failures,
    )
    if not report.passed:
        raise PreservationError("LAS preservation verification failed:\n  - " + "\n  - ".join(failures))
    return report
