"""Atomic LAS/LAZ writer with mandatory immediate reopen preservation verification."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import laspy
import numpy as np

from sptinvisualizer.io.extra_bytes import DiagnosticExtraBytes
from sptinvisualizer.io.pdrf_migration import MigrationProvenance, build_output_las
from sptinvisualizer.io.preservation import PreservationReport, verify_las_preservation


def _atomic_write_las(las: laspy.LasData, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".las"
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_las_", suffix=suffix)
    os.close(fd)
    try:
        las.write(tmp_name)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_classified_las(
    src_path: str | Path,
    out_path: str | Path,
    new_classification: np.ndarray,
    extra_bytes: DiagnosticExtraBytes | None = None,
    profile: str = "A",
    write_laz: bool = False,
) -> tuple[Path, MigrationProvenance, PreservationReport]:
    """Write classified LAS (and optional LAZ) atomically, then verify reopen preservation."""
    src_p = Path(src_path).resolve()
    out_p = Path(out_path).resolve()
    if src_p == out_p:
        raise ValueError(
            f"Refusing to overwrite original input LAS file: {src_p}"
        )

    src_las = laspy.read(src_p)
    out_las, provenance = build_output_las(
        src_las,
        new_classification=new_classification,
        extra_bytes=extra_bytes,
        profile=profile,
    )

    _atomic_write_las(out_las, out_p)
    report = verify_las_preservation(
        src_path=src_p,
        out_path=out_p,
        provenance=provenance,
        expected_classification=new_classification,
        expect_extra_bytes=extra_bytes is not None,
    )

    if write_laz:
        laz_p = out_p.with_suffix(".laz")
        if laz_p == src_p:
            raise ValueError(f"Refusing to overwrite original input LAZ file: {laz_p}")
        _atomic_write_las(out_las, laz_p)
        verify_las_preservation(
            src_path=src_p,
            out_path=laz_p,
            provenance=provenance,
            expected_classification=new_classification,
            expect_extra_bytes=extra_bytes is not None,
        )

    return out_p, provenance, report
