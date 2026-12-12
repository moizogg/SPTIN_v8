"""Phase 10 acceptance tests: full production pipeline, degradation isolation, splits, and metrics."""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np
import pytest

from sptinvisualizer.config import PipelineConfig
from sptinvisualizer.core.hashing import sha256_file
from sptinvisualizer.pipeline import run_production_pipeline
from sptinvisualizer.validation import (
    create_spatial_block_split,
    evaluate_building_objects_rutzinger,
    evaluate_ground_sithole_vosselman,
    evaluate_point_classification,
    evaluate_risk_coverage,
    evaluate_support_centroids,
    export_pilot_tile_for_cloudcompare,
)
from tests.fixtures.synthetic_las import write_synthetic_las

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_full_corridor_fixture(path: Path) -> tuple[Path, np.ndarray]:
    """Create a synthetic corridor LAS (PDRF 2, zero returns) + test-only DALES probs."""
    rng = np.random.default_rng(2026)
    # 1. Ground [0..90] x [-15..30] at Z=100 (neutral grey asphalt strip in Y=[10..18], grass elsewhere)
    gx, gy = np.meshgrid(np.linspace(0.0, 90.0, 37), np.linspace(-15.0, 30.0, 19))
    ground_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 100.0)])
    n_ground = len(ground_pts)
    road_zone = (ground_pts[:, 1] >= 10.0) & (ground_pts[:, 1] <= 18.0)

    # 2. Building flat roof [10..18] x [-12..-4] at Z=106.0 (area ~64 m^2)
    bx, by = np.meshgrid(np.linspace(10.0, 18.0, 9), np.linspace(-12.0, -4.0, 9))
    bldg_pts = np.column_stack([bx.ravel(), by.ravel(), np.full(bx.size, 106.0)])
    n_bldg = len(bldg_pts)

    # 3. Utility Poles at (20, 0) & (70, 0) + 2 catenary conductors + 1 guard wire
    p1 = np.column_stack([np.full(20, 20.0) + rng.normal(0, 0.04, 20), rng.normal(0, 0.04, 20), np.linspace(100.4, 112.0, 20)])
    p2 = np.column_stack([np.full(20, 70.0) + rng.normal(0, 0.04, 20), rng.normal(0, 0.04, 20), np.linspace(100.4, 112.0, 20)])
    s_vals = np.linspace(21.0, 69.0, 32)
    a_sag = 220.0
    w1 = np.column_stack([s_vals, np.full_like(s_vals, -0.8), (111.5 - a_sag) + a_sag * np.cosh((s_vals - 45.0) / a_sag)])
    w2 = np.column_stack([s_vals, np.full_like(s_vals, 0.8), (111.5 - a_sag) + a_sag * np.cosh((s_vals - 45.0) / a_sag)])
    wg = np.column_stack([s_vals, np.zeros_like(s_vals), (114.5 - a_sag) + a_sag * np.cosh((s_vals - 45.0) / a_sag)])

    # 4. Light Pole at (45, 9) beside road strip
    lp = np.column_stack([np.full(18, 45.0) + rng.normal(0, 0.04, 18), np.full(18, 9.0) + rng.normal(0, 0.04, 18), np.linspace(100.3, 109.0, 18)])

    xyz = np.vstack([ground_pts, bldg_pts, p1, p2, w1, w2, wg, lp])
    n = len(xyz)

    write_synthetic_las(
        path,
        pdrf=2,
        n_points=n,
        include_class12=False,
        include_extra_dim=False,
        include_crs_vlr=False,
        zero_returns=True,
    )
    las = laspy.read(path)
    ox, oy, oz = las.header.offsets
    las.x = ox + xyz[:, 0]
    las.y = oy + xyz[:, 1]
    las.z = oz + (xyz[:, 2] - 100.0)

    rgb = np.full((n, 3), [10000, 42000, 12000], dtype=np.uint16)  # Green grass default
    rgb[:n_ground][road_zone] = [24000, 24200, 24100]  # Neutral grey asphalt road
    las.red = rgb[:, 0]
    las.green = rgb[:, 1]
    las.blue = rgb[:, 2]
    las.update_header()
    las.write(path)

    probs = np.full((n, 8), 0.01, dtype=np.float16)
    probs[:n_ground, 0] = 0.93
    probs[n_ground : n_ground + n_bldg, 7] = 0.93
    idx0 = n_ground + n_bldg
    probs[idx0 : idx0 + 40, 6] = 0.93  # Utility poles
    probs[idx0 + 40 : idx0 + 40 + 96, 4] = 0.93  # Wires
    probs[idx0 + 40 + 96 :, 6] = 0.93  # Light pole
    return path, probs


@pytest.mark.acceptance
def test_production_pipeline_end_to_end_and_specialist_isolation(tmp_path: Path) -> None:
    """Verify full synthetic production pipeline, vector export, Gate-6 preservation, and GridNet isolation."""
    src_las, synth_probs = _make_full_corridor_fixture(tmp_path / "corridor.las")
    src_sha = sha256_file(src_las)
    out_las = tmp_path / "corridor_V8_SynthTest.las"
    vec_dir = tmp_path / "vectors"

    cfg = PipelineConfig(
        cache_dir=str(tmp_path / "cache"),
        artifacts_dir=str(tmp_path / "artifacts"),
        logs_dir=str(tmp_path / "logs"),
    )
    cfg.models.manifest_path = str(REPO_ROOT / "configs" / "model_compatibility_manifest.json")
    cfg.preprocessing.smrf_cell_m = 2.0
    cfg.preprocessing.smrf_window_m = 18.0
    cfg.preprocessing.csf_resolution_m = 2.0
    cfg.preprocessing.pca_knn = 10
    cfg.models.enable_gridnet_spt = True

    class _FailingGridNet:
        def infer_cloud_tiled(self, *args, **kwargs):
            raise RuntimeError("Simulated Gate-8 OOM failure")

    res = run_production_pipeline(
        src_las,
        out_las,
        cfg,
        dales_probs=synth_probs,
        gridnet_adapter=_FailingGridNet(),  # type: ignore[arg-type]
        export_vectors_dir=vec_dir,
    )

    assert res.preservation_report.passed is True
    assert sha256_file(src_las) == src_sha
    assert res.specialist_status["gridnet"].startswith("DEGRADED:")
    assert res.specialist_status["geometry_roofs"] == "OK"
    assert res.specialist_status["geometry_wires_supports"] == "OK"
    assert res.specialist_status["geometry_roads"] == "OK"
    assert res.run_provenance.calibration_applied is False
    assert (vec_dir / "catenaries.geojson").is_file()
    assert (vec_dir / "catenaries.dxf").is_file()

    reopened = laspy.read(out_las)
    cls = np.asarray(reopened.classification)
    assert 2 in cls and 11 in cls and 6 in cls and 14 in cls and 13 in cls and 64 in cls
    asset_types = set(np.asarray(reopened.asset_type).tolist())
    assert 2 in asset_types and 3 in asset_types


@pytest.mark.acceptance
def test_spatial_block_split_and_dual_tier_metrics(tmp_path: Path) -> None:
    """Verify >=20m leakage-free spatial blocking and all dual-tier validation metrics."""
    rng = np.random.default_rng(99)
    xy = rng.uniform(0.0, 320.0, size=(2000, 2))
    split = create_spatial_block_split(xy, block_size_m=60.0, buffer_m=20.0)
    assert np.any(split.train_mask) and np.any(split.val_mask) and np.any(split.test_mask)
    assert np.sum(split.train_mask & split.val_mask) == 0

    # Pilot tile crop
    src_las = write_synthetic_las(tmp_path / "full.las", pdrf=2, n_points=100)
    pilot_tile = export_pilot_tile_for_cloudcompare(src_las, tmp_path / "pilot_100m.las", tile_size_m=80.0)
    assert pilot_tile.is_file()

    # Rule 12 guard: refuse accuracy reporting without valid reference labels
    with pytest.raises(ValueError, match="without valid reference labels"):
        evaluate_point_classification(np.full(10, -1), np.ones(10))

    y_true = np.array([2, 2, 11, 6, 6, 14, 15, 64, 64, 1])
    y_pred = np.array([2, 11, 11, 6, 6, 14, 15, 64, 1, 1])
    pt_m = evaluate_point_classification(y_true, y_pred)
    assert pt_m["labeled_count"] == 10
    assert "Terrain surface" in pt_m["parent_metrics"]
    assert "Support structure" in pt_m["parent_metrics"]

    sv = evaluate_ground_sithole_vosselman(np.isin(y_true, [2, 11]), np.isin(y_pred, [2, 11]))
    assert sv["total_error"] == 0.0

    rutz = evaluate_building_objects_rutzinger(
        np.array([0, 0, 1, 1, 1, 2, 2, 2]),
        np.array([0, 0, 10, 10, 10, 20, 20, 0]),
    )
    assert rutz["completeness"] == 1.0 and rutz["quality"] == 1.0

    cent = evaluate_support_centroids(
        np.array([[0.0, 0.0], [40.0, 0.0]]),
        np.array([[0.2, 0.1], [39.9, -0.2]]),
        radius_m=1.0,
    )
    assert cent["f1"] == 1.0 and cent["mean_centroid_error_m"] < 0.5

    rc = evaluate_risk_coverage(
        y_true,
        y_pred,
        confidence=np.array([0.9, 0.4, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.3, 0.2]),
        disagreement=np.zeros(10),
    )
    assert len(rc) == 4
