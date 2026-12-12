"""Phase 8 unit tests for conditional Gate-8 GridNet-HD specialist adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sptinvisualizer.models import (
    GRIDNET_CLASS_NAMES,
    ModalityCompatibilityError,
    load_model_manifest,
    normalize_gridnet_rgb_and_hsv,
    validate_modality_compatibility,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "configs" / "model_compatibility_manifest.json"


@pytest.mark.unit
def test_gridnet_manifest_and_modality_contract() -> None:
    """GridNet manifest matches verified 11 classes, RGB+HSV features, and no intensity."""
    specs = load_model_manifest(MANIFEST_PATH)
    g = specs["spt_gridnet_hd"]
    assert g.num_classes == 11
    assert tuple(g.class_names) == GRIDNET_CLASS_NAMES
    assert g.nir_required is False
    assert g.raw["intensity_used"] is False

    validate_modality_compatibility(g, has_rgb=True, has_intensity=False, has_nir=False)
    with pytest.raises(ModalityCompatibilityError, match="rgb"):
        validate_modality_compatibility(g, has_rgb=False, has_intensity=True, has_nir=False)


@pytest.mark.unit
def test_gridnet_rgb_and_hsv_normalization_preserves_raw() -> None:
    """RGB uint16 -> float32 [0,1] + derived HSV [0,1] without mutating raw array."""
    raw = np.array(
        [
            [0, 0, 0],
            [65535, 0, 0],
            [0, 65535, 0],
            [0, 0, 65535],
            [32768, 32768, 32768],
        ],
        dtype=np.uint16,
    )
    raw_copy = raw.copy()
    rgb, hsv = normalize_gridnet_rgb_and_hsv(raw)

    assert np.array_equal(raw, raw_copy)
    assert rgb.dtype == np.float32 and hsv.dtype == np.float32
    assert np.all((rgb >= 0.0) & (rgb <= 1.0))
    assert np.all((hsv >= 0.0) & (hsv <= 1.0))
    # Pure red -> H=0, S=1, V=1; pure green -> H=1/3; pure blue -> H=2/3
    assert abs(float(hsv[1, 0]) - 0.0) < 1e-5 and abs(float(hsv[1, 1]) - 1.0) < 1e-5
    assert abs(float(hsv[2, 0]) - (1.0 / 3.0)) < 1e-5
    assert abs(float(hsv[3, 0]) - (2.0 / 3.0)) < 1e-5
    assert abs(float(hsv[4, 1])) < 1e-5


@pytest.mark.gpu
def test_gridnet_gate8a_single_tile_t4_marker() -> None:
    """Gate 8A single-tile T4 VRAM/time test; skipped locally as NOT TESTED until Colab T4 run."""
    pytest.skip("NOT TESTED: requires live Colab NVIDIA T4 GPU runtime with env-gridnet-spt")
