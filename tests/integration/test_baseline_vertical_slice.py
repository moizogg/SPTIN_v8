"""Phase 6 CPU integration test for the baseline vertical slice (uses test-only fixture probs)."""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np
import pytest

from sptinvisualizer.config import PipelineConfig
from sptinvisualizer.core.hashing import sha256_file
from sptinvisualizer.pipeline import run_baseline_pipeline
from tests.fixtures.synthetic_las import write_synthetic_las

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_structured_scene_las(path: Path) -> tuple[Path, np.ndarray]:
    """Create synthetic PDRF-2 LAS (with UE4 scrambled bbox & zero returns) + test-only probs."""
    # Ground grid [0..24] x [0..24], plus 1 point outside ground bbox (X=30) with Veg label
    gx, gy = np.meshgrid(np.linspace(0.0, 24.0, 13), np.linspace(0.0, 24.0, 13))
    ground_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 100.0)])  # 169 pts

    # Building roof [6..12] x [6..12] at Z=108
    bx, by = np.meshgrid(np.linspace(6.0, 12.0, 5), np.linspace(6.0, 12.0, 5))
    bldg_pts = np.column_stack([bx.ravel(), by.ravel(), np.full(bx.size, 108.0)])  # 25 pts

    # Vegetation at (18, 18) with Z=100.42 (low <0.5m, above 0.35m SMRF/CSF), 101.2 (med), 104.0 (high)
    veg_valid_pts = np.array(
        [[18.0, 18.0, 100.42], [18.2, 18.0, 101.2], [18.4, 18.0, 104.0]], dtype=np.float64
    )
    # Vegetation outside global ground bbox (X=30 -> hag_valid=0 -> must abstain to Class 1!)
    veg_oob_pt = np.array([[30.0, 12.0, 105.0]], dtype=np.float64)
    # Pole (DALES 6 -> Class 64, asset_type=0) & Power line (DALES 4 -> Class 14)
    pole_pt = np.array([[4.0, 20.0, 106.0]], dtype=np.float64)
    wire_pt = np.array([[5.0, 20.0, 109.0]], dtype=np.float64)

    xyz = np.vstack([ground_pts, bldg_pts, veg_valid_pts, veg_oob_pt, pole_pt, wire_pt])
    n = len(xyz)

    # Start from synthetic PDRF 2 template with scrambled UE4 bbox and zero returns
    write_synthetic_las(
        path,
        pdrf=2,
        n_points=n,
        include_class12=False,
        include_extra_dim=False,
        include_crs_vlr=False,
        scramble_header_bbox=False,
        zero_returns=True,
    )
    las = laspy.read(path)
    ox, oy, oz = las.header.offsets
    las.x = ox + xyz[:, 0]
    las.y = oy + xyz[:, 1]
    las.z = oz + (xyz[:, 2] - 100.0)
    las.update_header()
    las.write(path)

    # Explicitly synthetic test-only probability fixture (never claimed as real neural output)
    probs = np.full((n, 8), 0.01, dtype=np.float16)
    ng = len(ground_pts)
    nb = len(bldg_pts)
    probs[:ng, 0] = 0.93  # Ground
    probs[ng : ng + nb, 7] = 0.93  # Buildings
    probs[ng + nb : ng + nb + 4, 1] = 0.93  # Vegetation (3 valid HAG + 1 OOB unknown HAG)
    probs[-2, 6] = 0.93  # Poles -> Class 64, asset_type=0
    probs[-1, 4] = 0.93  # Power lines -> Class 14
    return path, probs


@pytest.mark.integration
def test_baseline_vertical_slice_end_to_end_and_cache_hit(tmp_path: Path) -> None:
    """Verify full CPU baseline vertical slice, preservation, parent safety, and cache reuse."""
    src_las, synth_probs = _make_structured_scene_las(tmp_path / "scene_p2.las")
    src_sha = sha256_file(src_las)
    out_las = tmp_path / "scene_V8_Baseline.las"

    cfg = PipelineConfig(
        cache_dir=str(tmp_path / "cache"),
        artifacts_dir=str(tmp_path / "artifacts"),
        logs_dir=str(tmp_path / "logs"),
    )
    cfg.models.manifest_path = str(REPO_ROOT / "configs" / "model_compatibility_manifest.json")
    cfg.preprocessing.smrf_cell_m = 1.5
    cfg.preprocessing.smrf_window_m = 16.0
    cfg.preprocessing.csf_resolution_m = 1.5

    # Refuses to fabricate predictions when both dales_probs and dales_adapter are None
    with pytest.raises(ValueError, match="never fabricates neural predictions"):
        run_baseline_pipeline(src_las, out_las, cfg)

    res1 = run_baseline_pipeline(src_las, out_las, cfg, dales_probs=synth_probs)
    assert res1.preservation_report.passed is True
    assert res1.migration_provenance.target_pdrf == 7
    assert res1.cache_hits["preprocessing"] is False
    assert res1.provenance_json_path.is_file()
    assert sha256_file(src_las) == src_sha

    reopened = laspy.read(out_las)
    cls = np.asarray(reopened.classification)
    # 1. Vegetation with valid HAG stratified 3 / 4 / 5; OOB unknown-HAG veg abstained to Class 1
    assert cls[194] == 3
    assert cls[195] == 4
    assert cls[196] == 5
    assert cls[197] == 1 and int(reopened.hag_valid[197]) == 0
    # 2. DALES Poles stays Class 64 with asset_type=0 (no arbitrary child split)
    assert cls[-2] == 64 and int(reopened.asset_type[-2]) == 0
    # 3. Power line -> Class 14
    assert cls[-1] == 14
    # 4. Never arbitrarily emits Road Class 11 from DALES Ground
    assert not np.any(cls == 11)

    # Re-run must hit preprocessing StageCache cleanly
    out_las_2 = tmp_path / "scene_V8_Baseline_rerun.las"
    res2 = run_baseline_pipeline(src_las, out_las_2, cfg, dales_probs=synth_probs)
    assert res2.cache_hits["preprocessing"] is True
    assert res2.preservation_report.passed is True
