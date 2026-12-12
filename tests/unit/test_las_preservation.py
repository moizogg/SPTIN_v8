"""Gate-6 LAS 1.4 preservation, PDRF migration, and read-only audit tests."""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np
import pytest

from sptinvisualizer.core.hashing import sha256_file
from sptinvisualizer.io import (
    CC_MAX_SAFE_INT,
    DiagnosticExtraBytes,
    PDRF_UPGRADE_MAP,
    PreservationError,
    inspect_las,
    load_source_las,
    verify_las_preservation,
    write_classified_las,
)
from tests.fixtures.synthetic_las import write_synthetic_las

REAL_SAMPLE_LAS = Path(r"C:\Users\Moiz\Downloads\Sample PCD las.las")
EXPECTED_SAMPLE_SHA256 = "122e9126c99b7727d33b24cc6beed3a8191e6d9f30b428766b5e2bd29daa1d12"


def _make_diagnostic_eb(n: int) -> DiagnosticExtraBytes:
    return DiagnosticExtraBytes(
        confidence=np.linspace(0.5, 0.99, n, dtype=np.float32),
        model_disagreement=np.linspace(0.0, 0.25, n, dtype=np.float32),
        asset_type=(np.arange(n) % 4).astype(np.uint8),
        object_id=(np.arange(n, dtype=np.int32) + 1),
        classification_source=((np.arange(n) % 7) + 1).astype(np.uint8),
        hag_valid=(np.arange(n) % 3).astype(np.uint8),
        anomaly_flag=(np.arange(n) % 2).astype(np.uint8),
    )


@pytest.mark.unit
def test_source_file_unmodified_and_overwrite_blocked(tmp_path: Path) -> None:
    """Rule 1: Never overwrite or modify the source LAS file."""
    src = write_synthetic_las(tmp_path / "src.las", pdrf=2, n_points=32)
    h_before = sha256_file(src)

    cls = np.full(32, 6, dtype=np.uint8)
    with pytest.raises(ValueError, match="Refusing to overwrite original input"):
        write_classified_las(src, src, cls, profile="A")

    out, prov, report = write_classified_las(
        src, tmp_path / "out.las", cls, extra_bytes=_make_diagnostic_eb(32), profile="A"
    )
    assert out.is_file()
    assert prov.converted_pdrf is True
    assert report.passed is True
    assert sha256_file(src) == h_before


@pytest.mark.unit
@pytest.mark.parametrize("src_pdrf", [0, 1, 2, 3, 4, 5])
def test_profile_a_migration_all_legacy_pdrfs(tmp_path: Path, src_pdrf: int) -> None:
    """Verify Gate-6 Profile A conversion across all legacy PDRFs 0-5 -> 6-10."""
    n = 64
    src = write_synthetic_las(tmp_path / f"src_pdrf{src_pdrf}.las", pdrf=src_pdrf, n_points=n)
    new_cls = np.tile(np.array([2, 6, 11, 13, 14, 15, 64, 1], dtype=np.uint8), n // 8)
    eb = _make_diagnostic_eb(n)

    out_path, prov, report = write_classified_las(
        src,
        tmp_path / f"out_pdrf{src_pdrf}.las",
        new_cls,
        extra_bytes=eb,
        profile="A",
    )

    assert report.passed is True
    assert prov.target_las_version == "1.4"
    assert prov.target_pdrf == PDRF_UPGRADE_MAP[src_pdrf]
    assert prov.legacy_class12_migrated_to_overlap_count == 8
    assert prov.scanner_channel_initialized is True
    assert prov.gps_time_synthesized is (src_pdrf in (0, 2))
    assert prov.nir_slot_zero_initialized_by_pdrf10_spec is (src_pdrf == 5)
    if src_pdrf in (4, 5):
        assert prov.waveform_vlrs_preserved == 1

    # Reopen independently to confirm CloudCompare Extra Bytes & zero Class 12
    reopened = laspy.read(out_path)
    assert len(reopened.points) == n
    assert np.all(reopened.classification != 12)
    assert np.array_equal(reopened.classification, new_cls)


@pytest.mark.unit
@pytest.mark.parametrize("src_pdrf", [6, 7, 9])
def test_profile_a_already_las14_zero_conversion(tmp_path: Path, src_pdrf: int) -> None:
    """Case 1: Source already PDRF 6-10 keeps exact PDRF & waveform VLRs/EVLRs unchanged."""
    n = 40
    src = write_synthetic_las(tmp_path / f"src_pdrf{src_pdrf}.las", pdrf=src_pdrf, n_points=n)
    new_cls = np.full(n, 64, dtype=np.uint8)
    _, prov, report = write_classified_las(
        src, tmp_path / f"out_pdrf{src_pdrf}.las", new_cls, extra_bytes=_make_diagnostic_eb(n), profile="A"
    )
    assert prov.converted_pdrf is False
    assert prov.target_pdrf == src_pdrf
    if src_pdrf == 9:
        assert prov.waveform_vlrs_preserved == 1
        assert prov.waveform_evlrs_preserved == 1
    assert report.passed is True


@pytest.mark.unit
def test_profile_b_zero_conversion_legacy_with_extended_class(tmp_path: Path) -> None:
    """Case 2B: Strict zero-conversion legacy keeps PDRF 2 and stores extended_class."""
    n = 48
    src = write_synthetic_las(tmp_path / "src_p2.las", pdrf=2, n_points=n)
    new_cls = np.tile(np.array([2, 6, 11, 14, 15, 64], dtype=np.uint8), n // 6)
    out_path, prov, report = write_classified_las(
        src, tmp_path / "out_b.las", new_cls, extra_bytes=_make_diagnostic_eb(n), profile="B"
    )
    assert prov.converted_pdrf is False
    assert prov.target_pdrf == 2
    assert prov.gps_time_synthesized is False
    assert report.passed is True

    reopened = laspy.read(out_path)
    assert int(reopened.header.point_format.id) == 2
    assert np.array_equal(reopened.extended_class, new_cls)
    assert np.all(np.asarray(reopened.classification) <= 31)
    assert not np.any(np.asarray(reopened.classification) == 12)


@pytest.mark.unit
def test_scrambled_bbox_and_zero_returns_audit_and_repair(tmp_path: Path) -> None:
    """Audit detects UE4 scrambled header bbox and 100% zero returns, and repairs bbox on export."""
    n = 40
    src = write_synthetic_las(
        tmp_path / "ue4_bug.las",
        pdrf=2,
        n_points=n,
        include_crs_vlr=False,
        scramble_header_bbox=True,
        zero_returns=True,
    )
    audit = inspect_las(src)
    codes = {a["code"] for a in audit.anomalies}
    assert "UE4_SCRAMBLED_HEADER_BBOX" in codes
    assert "ALL_ZERO_RETURN_NUMBERS" in codes
    assert "MISSING_CRS_VLR" in codes
    assert audit.has_valid_returns is False
    assert audit.zero_return_fraction == 1.0
    assert audit.recommended_profile_a_pdrf == 7

    new_cls = np.full(n, 2, dtype=np.uint8)
    out_path, prov, report = write_classified_las(
        src, tmp_path / "ue4_fixed.las", new_cls, extra_bytes=_make_diagnostic_eb(n), profile="A"
    )
    assert prov.header_bbox_repaired is True
    assert report.passed is True
    reopened = laspy.read(out_path)
    assert all(mn <= mx for mn, mx in zip(reopened.header.mins, reopened.header.maxs))


@pytest.mark.unit
def test_extra_bytes_idempotency_and_cc_limit(tmp_path: Path) -> None:
    """Re-exporting never duplicates Extra Bytes; object_id >= 2^24 fails loudly."""
    n = 16
    src = write_synthetic_las(tmp_path / "src.las", pdrf=6, n_points=n)
    eb_bad = _make_diagnostic_eb(n)
    eb_bad.object_id[0] = CC_MAX_SAFE_INT
    with pytest.raises(ValueError, match="CloudCompare float32-safe"):
        write_classified_las(src, tmp_path / "bad.las", np.full(n, 2, dtype=np.uint8), extra_bytes=eb_bad)

    eb_good = _make_diagnostic_eb(n)
    out1, _, _ = write_classified_las(
        src, tmp_path / "out1.las", np.full(n, 2, dtype=np.uint8), extra_bytes=eb_good
    )
    out2, _, report2 = write_classified_las(
        out1, tmp_path / "out2.las", np.full(n, 6, dtype=np.uint8), extra_bytes=eb_good
    )
    assert report2.passed is True
    reopened = laspy.read(out2)
    extra_names = [d.name for d in reopened.point_format.extra_dimensions]
    assert len(extra_names) == len(set(extra_names))


@pytest.mark.unit
def test_preservation_verifier_rejects_corrupted_output(tmp_path: Path) -> None:
    """Preservation verifier must fail loudly if coordinates are tampered."""
    n = 24
    src = write_synthetic_las(tmp_path / "src.las", pdrf=2, n_points=n)
    new_cls = np.full(n, 6, dtype=np.uint8)
    out_path, prov, _ = write_classified_las(
        src, tmp_path / "out.las", new_cls, extra_bytes=_make_diagnostic_eb(n)
    )

    tampered = laspy.read(out_path)
    tampered.X[0] += 1
    tampered.write(out_path)

    with pytest.raises(PreservationError, match="X_int32"):
        verify_las_preservation(src, out_path, prov, expected_classification=new_cls)


@pytest.mark.unit
def test_laz_roundtrip_preservation(tmp_path: Path) -> None:
    """Verify LAZ compression export passes exact reopen verification via lazrs."""
    n = 32
    src = write_synthetic_las(tmp_path / "src.las", pdrf=2, n_points=n)
    new_cls = np.full(n, 14, dtype=np.uint8)
    out_las, _, report = write_classified_las(
        src,
        tmp_path / "out.las",
        new_cls,
        extra_bytes=_make_diagnostic_eb(n),
        profile="A",
        write_laz=True,
    )
    assert report.passed is True
    assert out_las.with_suffix(".laz").is_file()


@pytest.mark.unit
def test_real_sample_pcd_read_only_audit_and_roundtrip(tmp_path: Path) -> None:
    """Read-only audit + temporary Profile A roundtrip check on real Sample PCD las.las."""
    if not REAL_SAMPLE_LAS.is_file():
        pytest.skip(f"Real sample LAS not found at {REAL_SAMPLE_LAS}")

    sha_before = sha256_file(REAL_SAMPLE_LAS)
    assert sha_before == EXPECTED_SAMPLE_SHA256

    _, orig_idx, audit = load_source_las(REAL_SAMPLE_LAS)
    assert audit.point_count == 579034
    assert len(orig_idx) == 579034
    assert orig_idx[0] == 0 and orig_idx[-1] == 579033
    assert audit.pdrf == 2
    assert audit.has_rgb is True
    assert audit.has_intensity is True
    assert audit.has_nir is False
    assert audit.has_valid_returns is False
    codes = {a["code"] for a in audit.anomalies}
    assert "UE4_SCRAMBLED_HEADER_BBOX" in codes
    assert "ALL_ZERO_RETURN_NUMBERS" in codes

    # Export a temporary Profile A test file into pytest tmp_path (NOT labeled Production/Baseline)
    tmp_out = tmp_path / "tmp_preservation_check.las"
    unclassified = np.ones(audit.point_count, dtype=np.uint8)
    eb = DiagnosticExtraBytes.zeros(audit.point_count)
    _, prov, report = write_classified_las(
        REAL_SAMPLE_LAS, tmp_out, unclassified, extra_bytes=eb, profile="A"
    )
    assert prov.target_pdrf == 7
    assert prov.gps_time_synthesized is True
    assert prov.header_bbox_repaired is True
    assert report.passed is True
    assert sha256_file(REAL_SAMPLE_LAS) == EXPECTED_SAMPLE_SHA256
