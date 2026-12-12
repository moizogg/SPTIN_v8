"""Phase 9 unit tests for hierarchical ontology, calibration, competence masks, and JSD."""

from __future__ import annotations

import numpy as np
import pytest

from sptinvisualizer.config import FusionConfig, GeometryConfig
from sptinvisualizer.fusion import (
    COMPETENCE_MASKS,
    IDX_TERRAIN,
    TemperatureScaler,
    compute_ece,
    map_dales_to_parent_probs,
    ontology_aligned_jsd,
    resolve_hierarchical_fusion,
)
from sptinvisualizer.geometry import compute_road_child_evidence, run_two_pass_wire_and_support
from sptinvisualizer.preprocessing import compute_local_pca_features


@pytest.mark.unit
def test_no_arbitrary_parent_splitting_of_dales_ground_or_pole() -> None:
    """DALES Ground stays Class 2 and DALES Poles stays parent 64/0 without independent child cues."""
    n = 10
    dales_probs = np.full((n, 8), 0.01, dtype=np.float32)
    dales_probs[:5, 0] = 0.93  # DALES Ground
    dales_probs[5:, 6] = 0.93  # DALES Poles

    parent = map_dales_to_parent_probs(dales_probs)
    assert np.all(parent[:5, IDX_TERRAIN] > 0.90)

    smrf = np.zeros(n, dtype=bool)
    smrf[:5] = True
    csf = smrf.copy()
    hag = np.full(n, 4.0, dtype=np.float32)
    hag[:5] = 0.0
    hag_valid = np.ones(n, dtype=np.uint8)
    anom = np.zeros(n, dtype=np.uint8)

    res = resolve_hierarchical_fusion(
        dales_probs, smrf, csf, hag, hag_valid, anom, FusionConfig()
    )
    assert np.all(res.classification[:5] == 2)
    assert not np.any(res.classification[:5] == 11)
    assert np.all(res.classification[5:] == 64)
    assert np.all(res.extra_bytes.asset_type[5:] == 0)
    assert res.calibration_applied is False


@pytest.mark.unit
def test_competence_masks_prevent_gridnet_noise_on_ground_or_building() -> None:
    """GridNet M_{m,c}=0 prevents GridNet wrong building/ground predictions from corrupting DALES."""
    n = 6
    dales_probs = np.full((n, 8), 0.01, dtype=np.float32)
    dales_probs[:, 7] = 0.93  # DALES strongly says Building

    # GridNet strongly disagrees on Building/Water (classes 9, 10), which have M_{gridnet, c}=0!
    gridnet_probs = np.full((n, 11), 0.01, dtype=np.float32)
    gridnet_probs[:, 9] = 0.90  # Water (excluded by M=0)

    smrf = np.zeros(n, dtype=bool)
    csf = np.zeros(n, dtype=bool)
    hag = np.full(n, 6.0, dtype=np.float32)
    hag_valid = np.ones(n, dtype=np.uint8)
    anom = np.zeros(n, dtype=np.uint8)

    res = resolve_hierarchical_fusion(
        dales_probs, smrf, csf, hag, hag_valid, anom, FusionConfig(), gridnet_probs=gridnet_probs
    )
    assert np.all(res.classification == 6)
    assert np.all(res.extra_bytes.model_disagreement < 0.05)


@pytest.mark.unit
def test_temperature_calibration_requires_labels_and_reduces_nll_ece() -> None:
    """Calibration refuses unlabeled data and reduces NLL + ECE on overconfident logits."""
    scaler = TemperatureScaler()
    logits = np.array([[5.0, 0.0], [0.0, 5.0]] * 20, dtype=np.float64)
    with pytest.raises(ValueError, match="without labeled validation data"):
        scaler.fit(logits, None, from_logits=True)
    with pytest.raises(ValueError, match="fewer than 10"):
        scaler.fit(logits, np.full(40, -1, dtype=np.int64), from_logits=True)

    # Overconfident logits with 20% label noise -> optimal T > 1 lowers NLL and ECE
    rng = np.random.default_rng(14)
    n = 200
    y_true = rng.integers(0, 2, size=n)
    raw_logits = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        c = y_true[i] if rng.random() > 0.20 else 1 - y_true[i]
        raw_logits[i, c] = 4.5
        raw_logits[i, 1 - c] = -4.5

    scaler.fit(raw_logits, y_true, from_logits=True)
    assert scaler.fitted is True
    assert scaler.temperature > 1.2
    assert scaler.nll_after < scaler.nll_before
    assert scaler.ece_after < scaler.ece_before
    cal_probs = scaler.transform(raw_logits, from_logits=True)
    assert compute_ece(cal_probs, y_true) == pytest.approx(scaler.ece_after, abs=1e-6)


@pytest.mark.unit
def test_ontology_aligned_jsd_and_abstention() -> None:
    """High expert disagreement (SMRF Terrain vs DALES Building) triggers JSD abstention to Class 1."""
    n = 4
    dales_probs = np.full((n, 8), 0.01, dtype=np.float32)
    # Point 0-1: both DALES and SMRF agree Terrain; Point 2-3: SMRF says Terrain, DALES says Building!
    dales_probs[:2, 0] = 0.93
    dales_probs[2:, 7] = 0.93

    smrf = np.array([True, True, True, False], dtype=bool)
    csf = np.array([True, True, False, False], dtype=bool)
    hag = np.array([0.0, 0.0, 5.0, 5.0], dtype=np.float32)
    hag_valid = np.ones(n, dtype=np.uint8)
    anom = np.zeros(n, dtype=np.uint8)

    res = resolve_hierarchical_fusion(
        dales_probs, smrf, csf, hag, hag_valid, anom, FusionConfig(tau_abstain=0.50, tau_disagree=0.30)
    )
    assert res.extra_bytes.model_disagreement[0] < 0.05
    assert res.extra_bytes.model_disagreement[2] > 0.30
    assert res.classification[0] == 2
    assert res.classification[2] == 1  # Abstained due to high JSD disagreement
    assert res.classification[3] == 6  # Agreed Building
