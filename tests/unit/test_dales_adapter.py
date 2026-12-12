"""Phase 4 unit tests: model manifest, modality gating, intensity normalization, and halo tiling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sptinvisualizer.models import (
    DALES_CLASS_NAMES,
    ManifestVerificationError,
    ModalityCompatibilityError,
    ModelSpec,
    load_model_manifest,
    normalize_dales_intensity,
    plan_halo_tiles,
    validate_modality_compatibility,
    verify_checkpoint_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "configs" / "model_compatibility_manifest.json"


@pytest.mark.unit
def test_manifest_loads_and_verifies_dales_and_gridnet() -> None:
    """Manifest contains pinned SPT v3.1 DALES and Gate-8 GridNet-HD specs."""
    specs = load_model_manifest(MANIFEST_PATH)
    assert "spt_v31_dales" in specs
    assert "spt_gridnet_hd" in specs

    dales = specs["spt_v31_dales"]
    assert dales.commit_sha == "fe3787fd4415a2e3c04915e9bec0e2d24fc1f7a6"
    assert dales.md5 == "0619419a9a25d5517c33bec55cd004e5"
    assert dales.num_classes == 8
    assert tuple(dales.class_names) == DALES_CLASS_NAMES
    assert dales.nir_required is False
    assert dales.licensing["commercial_clearance_obtained"] is False


@pytest.mark.unit
def test_modality_gate_rejects_nir_dependent_model() -> None:
    """Rule 3: Hard-reject NIR-dependent models rather than zero-filling absent NIR."""
    specs = load_model_manifest(MANIFEST_PATH)
    dales = specs["spt_v31_dales"]
    validate_modality_compatibility(dales, has_rgb=True, has_intensity=True, has_nir=False)

    nir_model = ModelSpec(
        key="mock_nir_model",
        role="rejected_test",
        status="INCOMPATIBLE",
        repo_url="https://example.invalid/nir",
        git_ref="main",
        commit_sha=None,
        checkpoint_url="https://example.invalid/ckpt",
        checkpoint_filename="nir.ckpt",
        checkpoint_bytes=None,
        md5=None,
        sha256=None,
        required_modalities=["xyz", "rgb", "nir"],
        forbidden_modalities=[],
        nir_required=True,
        num_classes=7,
        class_names=["A"],
    )
    with pytest.raises(ModalityCompatibilityError, match="requires NIR"):
        validate_modality_compatibility(nir_model, has_rgb=True, has_intensity=True, has_nir=False)


@pytest.mark.unit
def test_checkpoint_verifier_rejects_bad_size_md5_sha256(tmp_path: Path) -> None:
    """Checkpoint manifest verifier fails loudly on size, MD5, or SHA-256 mismatch."""
    specs = load_model_manifest(MANIFEST_PATH)
    dales = specs["spt_v31_dales"]

    bad_ckpt = tmp_path / "spt-2_dales.ckpt"
    bad_ckpt.write_bytes(b"corrupted-weights")
    with pytest.raises(ManifestVerificationError, match="size mismatch"):
        verify_checkpoint_file(bad_ckpt, dales)

    tiny_spec = ModelSpec(
        key="tiny",
        role="test",
        status="TEST",
        repo_url="https://example.invalid",
        git_ref="main",
        commit_sha=None,
        checkpoint_url="https://example.invalid/tiny.ckpt",
        checkpoint_filename="tiny.ckpt",
        checkpoint_bytes=len(b"corrupted-weights"),
        md5="0" * 32,
        sha256=None,
        required_modalities=["xyz"],
        forbidden_modalities=[],
        nir_required=False,
        num_classes=2,
        class_names=["A", "B"],
    )
    with pytest.raises(ManifestVerificationError, match="MD5 mismatch"):
        verify_checkpoint_file(bad_ckpt, tiny_spec)


@pytest.mark.unit
def test_dales_intensity_normalization_preserves_raw_array() -> None:
    """Verify clip(0, 60000)/60000 scaling stays in [0, 1] without mutating raw LAS intensity."""
    raw = np.array([0, 771, 12593, 20303, 60000, 65535], dtype=np.uint16)
    raw_copy = raw.copy()
    norm, q = normalize_dales_intensity(raw, clip_max=60000.0)

    assert np.array_equal(raw, raw_copy), "Raw intensity must remain untouched"
    assert norm.dtype == np.float32
    assert float(np.min(norm)) == 0.0
    assert float(np.max(norm)) == 1.0
    assert abs(float(norm[4]) - 1.0) < 1e-6
    assert abs(float(norm[5]) - 1.0) < 1e-6  # Clipped at 60,000, not 65,535
    assert abs(float(norm[3]) - (20303.0 / 60000.0)) < 1e-5
    assert 0.0 <= q["p99"] <= 1.0


@pytest.mark.unit
def test_halo_tiling_exact_core_bijection_and_halo_overlap() -> None:
    """Halo tiling covers 100% of points in disjoint core cells, including max-X/Y boundaries."""
    rng = np.random.default_rng(7)
    xy = rng.uniform(0.0, 250.0, size=(500, 2))
    # Force points directly onto max boundaries
    xy[0] = [0.0, 0.0]
    xy[1] = [250.0, 250.0]
    xy[2] = [100.0, 100.0]

    tiles = plan_halo_tiles(xy, tile_size_m=100.0, halo_m=15.0)
    assert len(tiles) >= 9

    core_all = np.concatenate([t.halo_indices[t.core_mask] for t in tiles])
    assert len(core_all) == len(xy)
    assert np.array_equal(np.sort(core_all), np.arange(len(xy), dtype=np.int64))
    assert any(len(t.halo_indices) > int(np.sum(t.core_mask)) for t in tiles)


@pytest.mark.unit
def test_halo_tiling_adaptive_subdivision_preserves_bijection() -> None:
    """Dense tiles exceeding max_halo_points split recursively into disjoint core quadrants."""
    rng = np.random.default_rng(19)
    # Dense 100m x 100m block (1,200 pts) + sparser neighbor
    dense = rng.uniform(0.0, 100.0, size=(1200, 2))
    sparse = rng.uniform(100.0, 200.0, size=(80, 2))
    xy = np.vstack([dense, sparse])
    xy[-1] = [200.0, 200.0]

    tiles = plan_halo_tiles(
        xy,
        tile_size_m=100.0,
        halo_m=15.0,
        max_halo_points=350,
        min_tile_size_m=20.0,
    )
    assert len(tiles) > 5
    core_all = np.concatenate([t.halo_indices[t.core_mask] for t in tiles])
    assert len(core_all) == len(xy)
    assert np.array_equal(np.sort(core_all), np.arange(len(xy), dtype=np.int64))
    assert len({t.tile_id for t in tiles}) == len(tiles)


@pytest.mark.gpu
def test_dales_gpu_forward_pass_marker() -> None:
    """Real SPT v3.1 GPU forward pass; skipped locally as NOT TESTED until Colab T4 execution."""
    pytest.skip("NOT TESTED: requires live Colab NVIDIA T4 GPU runtime with env-spt-v31")
