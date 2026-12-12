"""Phase 3 tests: non-destructive anomaly flags, SMRF/CSF, DTM, 5-check hag_valid, and PCA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio

from sptinvisualizer.config import PreprocessingConfig
from sptinvisualizer.core.hashing import sha256_file
from sptinvisualizer.io import load_source_las
from sptinvisualizer.preprocessing import (
    AGREEMENT_BOTH,
    AGREEMENT_CSF_ONLY,
    AGREEMENT_SMRF_ONLY,
    ANOMALY_ELM,
    ANOMALY_SOR,
    HAG_INVALID_UNKNOWN,
    HAG_VALID_DELAUNAY,
    HAG_VALID_NEAREST_FALLBACK,
    build_cached_dtm,
    classify_ground_evidence,
    compute_anomaly_flags,
    compute_local_pca_features,
    compute_robust_hag,
)

REAL_SAMPLE_LAS = Path(r"C:\Users\Moiz\Downloads\Sample PCD las.las")
EXPECTED_SAMPLE_SHA256 = "122e9126c99b7727d33b24cc6beed3a8191e6d9f30b428766b5e2bd29daa1d12"


def _make_grid_ground(nx: int = 12, ny: int = 12, spacing: float = 2.0, z0: float = 100.0) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(nx) * spacing, np.arange(ny) * spacing)
    zs = np.full_like(xs, z0, dtype=np.float64)
    return np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])


@pytest.mark.unit
def test_non_destructive_anomaly_flags_preserve_all_points() -> None:
    """ELM and SOR flag low/isolated outliers non-destructively without deleting any points."""
    rng = np.random.default_rng(1)
    ground = _make_grid_ground(15, 15, spacing=1.5, z0=100.0)
    ground += rng.normal(0.0, 0.02, size=ground.shape)
    # Inject 2 extreme low ELM outliers and 2 isolated far SOR points
    outliers = np.array(
        [
            [10.0, 10.0, 75.0],
            [12.0, 12.0, 80.0],
            [80.0, 80.0, 180.0],
            [85.0, 85.0, 185.0],
        ],
        dtype=np.float64,
    )
    xyz = np.vstack([ground, outliers])
    cfg = PreprocessingConfig(elm_cell_m=10.0, elm_threshold_m=1.0, sor_mean_k=8, sor_multiplier=2.0)

    res = compute_anomaly_flags(xyz, cfg)
    assert len(res.anomaly_flag) == len(xyz)
    assert (res.anomaly_flag[-4] & ANOMALY_ELM) != 0
    assert (res.anomaly_flag[-3] & ANOMALY_ELM) != 0
    assert (res.anomaly_flag[-2] & ANOMALY_SOR) != 0
    assert (res.anomaly_flag[-1] & ANOMALY_SOR) != 0
    assert res.total_flagged >= 4


@pytest.mark.unit
def test_smrf_and_csf_execution_and_ground_agreement() -> None:
    """SMRF and CSF identify flat ground and reject a tall building block and flagged outliers."""
    ground = _make_grid_ground(20, 20, spacing=1.5, z0=50.0)
    # Building roof block at Z = 60 m
    bx, by = np.meshgrid(np.linspace(10.0, 18.0, 8), np.linspace(10.0, 18.0, 8))
    roof = np.column_stack([bx.ravel(), by.ravel(), np.full(bx.size, 60.0)])
    low_outlier = np.array([[15.0, 15.0, 20.0]], dtype=np.float64)
    xyz = np.vstack([ground, roof, low_outlier])
    n = len(xyz)

    ret_num = np.ones(n, dtype=np.uint8)
    num_ret = np.ones(n, dtype=np.uint8)
    anomaly_flag = np.zeros(n, dtype=np.uint8)
    anomaly_flag[-1] = ANOMALY_ELM

    cfg = PreprocessingConfig(smrf_cell_m=1.5, smrf_window_m=18.0, csf_resolution_m=1.5)
    g = classify_ground_evidence(xyz, ret_num, num_ret, anomaly_flag, cfg, has_valid_returns=True)

    assert len(g.smrf_mask) == n
    assert g.returns_mode_used == "last,only"
    assert np.mean(g.smrf_mask[: len(ground)]) > 0.90
    assert np.mean(g.csf_mask[: len(ground)]) > 0.90
    assert not np.any(g.smrf_mask[len(ground) : len(ground) + len(roof)])
    assert not g.smrf_mask[-1] and not g.csf_mask[-1]
    assert np.any(g.ground_agreement == AGREEMENT_BOTH)


@pytest.mark.unit
def test_smrf_csf_zero_return_fallback() -> None:
    """100% zero return numbers automatically trigger PDAL all-returns fallback."""
    ground = _make_grid_ground(16, 16, spacing=1.5, z0=10.0)
    roof = _make_grid_ground(5, 5, spacing=1.0, z0=20.0) + np.array([8.0, 8.0, 0.0])
    xyz = np.vstack([ground, roof])
    n = len(xyz)
    zeros = np.zeros(n, dtype=np.uint8)

    cfg = PreprocessingConfig(smrf_cell_m=1.5, smrf_window_m=15.0, csf_resolution_m=1.5)
    g = classify_ground_evidence(xyz, zeros, zeros, zeros, cfg, has_valid_returns=False)

    assert g.returns_mode_used == "first,intermediate,last,only"
    assert g.diagnostics["multi_return_smrf_ground_count"] is None
    assert np.mean(g.smrf_mask[: len(ground)]) > 0.90
    assert not np.any(g.smrf_mask[len(ground) :])


@pytest.mark.unit
def test_ground_disagreement_detection() -> None:
    """Ground agreement distinguishes both-agree vs SMRF-only vs CSF-only on stepped terrain."""
    ground = _make_grid_ground(24, 24, spacing=1.5, z0=0.0)
    # Sharp ridge / low step (0.45 m) where rigid CSF and morphological SMRF can differ
    step = _make_grid_ground(6, 6, spacing=1.5, z0=0.45) + np.array([12.0, 12.0, 0.0])
    xyz = np.vstack([ground, step])
    n = len(xyz)
    ones = np.ones(n, dtype=np.uint8)
    zeros = np.zeros(n, dtype=np.uint8)

    cfg = PreprocessingConfig(
        smrf_cell_m=1.5,
        smrf_window_m=16.0,
        smrf_threshold_m=0.20,
        csf_resolution_m=1.5,
        csf_threshold_m=0.80,
        csf_rigidness=1,
    )
    g = classify_ground_evidence(xyz, ones, ones, zeros, cfg, has_valid_returns=True)
    disagreed = (g.ground_agreement == AGREEMENT_SMRF_ONLY) | (
        g.ground_agreement == AGREEMENT_CSF_ONLY
    )
    assert np.any(disagreed)
    assert g.diagnostics["disagree_count"] == int(np.sum(disagreed))


@pytest.mark.unit
def test_valid_delaunay_triangulation_hag() -> None:
    """Elevated point enclosed by non-degenerate ground triangles gets hag_valid=1."""
    ground = _make_grid_ground(10, 10, spacing=2.0, z0=100.0)
    query = np.array([[9.0, 9.0, 105.0]], dtype=np.float64)
    xyz = np.vstack([ground, query])
    gmask = np.zeros(len(xyz), dtype=bool)
    gmask[: len(ground)] = True

    res = compute_robust_hag(xyz, gmask, PreprocessingConfig(hag_delaunay_count=10))
    assert res.hag_valid[-1] == HAG_VALID_DELAUNAY
    assert abs(float(res.hag[-1]) - 5.0) < 0.05


@pytest.mark.unit
def test_nearest_ground_fallback_within_dmax() -> None:
    """Point inside global bbox, within d_max, outside local k-neighbor hull gets hag_valid=2."""
    # Ground in two disconnected clusters creating an interior corridor where nearest k=4 lie on one side
    left_strip = np.column_stack(
        [
            np.repeat([0.0, 1.0], 6),
            np.tile(np.linspace(0.0, 20.0, 6), 2),
            np.full(12, 10.0),
        ]
    )
    right_strip = np.column_stack(
        [
            np.repeat([14.0, 15.0], 6),
            np.tile(np.linspace(0.0, 20.0, 6), 2),
            np.full(12, 10.0),
        ]
    )
    ground = np.vstack([left_strip, right_strip])
    # Query at X=3.0, Y=10.0 is inside global X=[0,15] bbox and d_nearest=2.0 <= d_max=10,
    # while its k=4 nearest ground neighbors all sit on X<=1.0 (not enclosing X=3.0)
    query = np.array([[3.0, 10.0, 16.0]], dtype=np.float64)
    xyz = np.vstack([ground, query])
    gmask = np.zeros(len(xyz), dtype=bool)
    gmask[: len(ground)] = True

    cfg = PreprocessingConfig(hag_delaunay_count=4, hag_max_nearest_dist_m=10.0)
    res = compute_robust_hag(xyz, gmask, cfg)
    assert res.hag_valid[-1] == HAG_VALID_NEAREST_FALLBACK
    assert abs(float(res.hag[-1]) - 6.0) < 0.05


@pytest.mark.unit
def test_degenerate_collinear_ground_neighbors_rejected() -> None:
    """Collinear local ground neighbors yielding spurious PDAL HAG=0 must become hag_valid=0 / NaN."""
    # Main ground far to the top-right (ensures global bbox covers everything), plus a collinear line at Y=0
    collinear_line = np.column_stack([np.linspace(0.0, 20.0, 11), np.zeros(11), np.full(11, 100.0)])
    far_corner = np.array([[0.0, 40.0, 100.0], [20.0, 40.0, 100.0], [10.0, 40.0, 100.0]])
    ground = np.vstack([collinear_line, far_corner])
    # Query sits at (10.0, 1.0, 105.0): nearest 8 ground neighbors are all on Y=0 (strictly collinear!)
    query = np.array([[10.0, 1.0, 105.0]], dtype=np.float64)
    xyz = np.vstack([ground, query])
    gmask = np.zeros(len(xyz), dtype=bool)
    gmask[: len(ground)] = True

    cfg = PreprocessingConfig(hag_delaunay_count=8, hag_max_nearest_dist_m=15.0)
    res = compute_robust_hag(xyz, gmask, cfg)
    assert res.hag_valid[-1] == HAG_INVALID_UNKNOWN
    assert np.isnan(res.hag[-1])
    assert res.diagnostics["degenerate_delaunay_count"] >= 1


@pytest.mark.unit
def test_degenerate_duplicate_xy_ground_neighbors_rejected() -> None:
    """Duplicate XY ground neighbors causing <3 unique XY coordinates become hag_valid=0 / NaN."""
    # Cluster of 8 identical XY ground points at (5, 5), plus far anchors to form global bbox
    dup_cluster = np.tile(np.array([[5.0, 5.0, 100.0]]), (8, 1))
    dup_cluster[:, 2] += np.linspace(0.0, 0.05, 8)
    far = np.array([[0.0, 0.0, 100.0], [50.0, 0.0, 100.0], [50.0, 50.0, 100.0], [0.0, 50.0, 100.0]])
    ground = np.vstack([dup_cluster, far])
    query = np.array([[5.5, 5.5, 108.0]], dtype=np.float64)
    xyz = np.vstack([ground, query])
    gmask = np.zeros(len(xyz), dtype=bool)
    gmask[: len(ground)] = True

    cfg = PreprocessingConfig(hag_delaunay_count=8, hag_max_nearest_dist_m=15.0)
    res = compute_robust_hag(xyz, gmask, cfg)
    assert res.hag_valid[-1] == HAG_INVALID_UNKNOWN
    assert np.isnan(res.hag[-1])


@pytest.mark.unit
def test_outside_global_bbox_is_unknown_nan() -> None:
    """Points outside global ground XY bbox (where PDAL assigns 0.0) must become hag_valid=0 / NaN."""
    ground = _make_grid_ground(8, 8, spacing=2.0, z0=100.0)  # [0..14] x [0..14]
    # Outside bbox at X=16.0 (only 2 m away, well within d_max, yet outside global bbox)
    query = np.array([[16.0, 6.0, 107.0]], dtype=np.float64)
    xyz = np.vstack([ground, query])
    gmask = np.zeros(len(xyz), dtype=bool)
    gmask[: len(ground)] = True

    res = compute_robust_hag(xyz, gmask, PreprocessingConfig(hag_max_nearest_dist_m=10.0))
    assert res.hag_valid[-1] == HAG_INVALID_UNKNOWN
    assert np.isnan(res.hag[-1])
    assert res.diagnostics["outside_global_bbox_count"] == 1


@pytest.mark.unit
def test_exceeding_max_nearest_ground_distance_is_unknown_nan() -> None:
    """Point inside global ground bbox over a wide void (> d_max) becomes hag_valid=0 / NaN."""
    left = _make_grid_ground(4, 4, spacing=2.0, z0=100.0)
    right = _make_grid_ground(4, 4, spacing=2.0, z0=100.0) + np.array([40.0, 0.0, 0.0])
    ground = np.vstack([left, right])
    query = np.array([[22.0, 3.0, 110.0]], dtype=np.float64)  # d_nearest = 16 m > d_max=10 m
    xyz = np.vstack([ground, query])
    gmask = np.zeros(len(xyz), dtype=bool)
    gmask[: len(ground)] = True

    res = compute_robust_hag(xyz, gmask, PreprocessingConfig(hag_max_nearest_dist_m=10.0))
    assert res.hag_valid[-1] == HAG_INVALID_UNKNOWN
    assert np.isnan(res.hag[-1])
    assert res.diagnostics["exceeded_dmax_count"] >= 1


@pytest.mark.unit
def test_dtm_generation_and_nodata_invalidates_hag(tmp_path: Path) -> None:
    """Cached IDW DTM nodata cells force hag_valid=0 and NaN HAG on overlying points."""
    ground = _make_grid_ground(12, 12, spacing=2.0, z0=100.0)
    q_valid = np.array([[5.0, 5.0, 104.0]], dtype=np.float64)
    q_nodata = np.array([[15.0, 15.0, 104.0]], dtype=np.float64)
    xyz = np.vstack([ground, q_valid, q_nodata])
    gmask = np.zeros(len(xyz), dtype=bool)
    gmask[: len(ground)] = True

    dtm_path = build_cached_dtm(xyz, gmask, tmp_path / "dtm.tif", resolution_m=1.0)
    # Paint a nodata patch right around (15.0, 15.0)
    with rasterio.open(dtm_path, "r+") as ds:
        arr = ds.read(1)
        row, col = ds.index(15.0, 15.0)
        arr[max(0, row - 1) : row + 2, max(0, col - 1) : col + 2] = ds.nodata
        ds.write(arr, 1)

    res = compute_robust_hag(
        xyz, gmask, PreprocessingConfig(dtm_resolution_m=1.0), dtm_path=dtm_path, require_dtm_valid=True
    )
    assert res.hag_valid[-2] == HAG_VALID_DELAUNAY
    assert abs(float(res.hag[-2]) - 4.0) < 0.05
    assert res.hag_valid[-1] == HAG_INVALID_UNKNOWN
    assert np.isnan(res.hag[-1])


@pytest.mark.unit
def test_local_pca_features_plane_vs_line() -> None:
    """PCA descriptors give high planarity on a roof plane and high linearity on a 1D wire."""
    plane = _make_grid_ground(8, 8, spacing=0.5, z0=10.0)
    wire = np.column_stack(
        [np.linspace(50.0, 70.0, 40), np.zeros(40), np.full(40, 20.0)]
    )
    xyz = np.vstack([plane, wire])
    pca = compute_local_pca_features(xyz, knn=10)

    assert len(pca.linearity) == len(xyz)
    assert pca.normals.shape == (len(xyz), 3)
    assert float(np.median(pca.planarity[: len(plane)])) > 0.65
    assert float(np.median(pca.linearity[len(plane) :])) > 0.9


@pytest.mark.unit
def test_real_sample_pcd_tile_phase3_smoke(tmp_path: Path) -> None:
    """Read-only 50m x 50m tile smoke test on real Sample PCD las.las."""
    if not REAL_SAMPLE_LAS.is_file():
        pytest.skip(f"Real sample LAS not found at {REAL_SAMPLE_LAS}")

    sha_before = sha256_file(REAL_SAMPLE_LAS)
    las, _, audit = load_source_las(REAL_SAMPLE_LAS)
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    xmin, ymin = float(np.min(x)), float(np.min(y))
    # Select a representative 60m x 60m tile near the center of the cloud
    cx, cy = xmin + 120.0, ymin + 120.0
    mask = (x >= cx) & (x < cx + 60.0) & (y >= cy) & (y < cy + 60.0)
    tile_xyz = np.column_stack([x[mask], y[mask], z[mask]])
    n_tile = len(tile_xyz)
    assert n_tile > 1000

    cfg = PreprocessingConfig()
    ret = np.asarray(las.return_number, dtype=np.uint8)[mask]
    nret = np.asarray(las.number_of_returns, dtype=np.uint8)[mask]

    anom = compute_anomaly_flags(tile_xyz, cfg)
    g = classify_ground_evidence(
        tile_xyz, ret, nret, anom.anomaly_flag, cfg, has_valid_returns=audit.has_valid_returns
    )
    hag_res = compute_robust_hag(tile_xyz, g.smrf_mask, cfg, dtm_path=tmp_path / "tile_dtm.tif")
    pca_res = compute_local_pca_features(tile_xyz, knn=cfg.pca_knn)

    # 100% point preservation & strict unknown=NaN invariant
    assert len(anom.anomaly_flag) == n_tile
    assert len(g.smrf_mask) == n_tile
    assert len(hag_res.hag) == n_tile
    assert len(pca_res.linearity) == n_tile
    assert g.returns_mode_used == "first,intermediate,last,only"
    assert np.all(np.isnan(hag_res.hag[hag_res.hag_valid == HAG_INVALID_UNKNOWN]))
    assert np.all(np.isfinite(hag_res.hag[hag_res.hag_valid > 0]))
    assert sha256_file(REAL_SAMPLE_LAS) == sha_before


@pytest.mark.unit
def test_ckdtree_sor_matches_outlier_flagging() -> None:
    """Fast chunked cKDTree SOR flags isolated outliers without deleting points."""
    from sptinvisualizer.preprocessing.anomaly import _compute_sor_mask_ckdtree

    ground = _make_grid_ground(15, 15, spacing=1.5, z0=100.0)
    outliers = np.array([[80.0, 80.0, 180.0], [85.0, 85.0, 185.0]], dtype=np.float64)
    xyz = np.vstack([ground, outliers])
    mask = _compute_sor_mask_ckdtree(xyz, mean_k=8, multiplier=2.0, chunk_size=100)
    assert len(mask) == len(xyz)
    assert bool(mask[-2]) and bool(mask[-1])
    assert int(np.sum(mask[:-2])) == 0


@pytest.mark.unit
def test_ckdtree_pca_plane_vs_line() -> None:
    """Fast chunked cKDTree PCA matches PDAL covariance/normal conventions and separates plane vs line."""
    from sptinvisualizer.preprocessing.pca import _compute_pca_ckdtree

    plane = _make_grid_ground(8, 8, spacing=0.5, z0=10.0)
    wire = np.column_stack([np.linspace(50.0, 70.0, 40), np.zeros(40), np.full(40, 20.0)])
    xyz = np.vstack([plane, wire])
    pca = _compute_pca_ckdtree(xyz, knn=10, chunk_size=50)
    assert len(pca.linearity) == len(xyz)
    assert pca.normals.shape == (len(xyz), 3)
    assert float(np.median(pca.planarity[: len(plane)])) > 0.65
    assert float(np.median(pca.linearity[len(plane) :])) > 0.9

    rng = np.random.default_rng(12)
    rand_pts = rng.normal(size=(80, 3))
    pdal_pca = compute_local_pca_features(rand_pts, knn=10)
    fast_pca = _compute_pca_ckdtree(rand_pts, knn=10, chunk_size=32)
    assert float(np.max(np.abs(pdal_pca.linearity - fast_pca.linearity))) < 1e-5
    assert float(np.max(np.abs(pdal_pca.planarity - fast_pca.planarity))) < 1e-5
    assert float(np.max(np.abs(pdal_pca.scattering - fast_pca.scattering))) < 1e-5
    assert float(np.max(np.abs(pdal_pca.verticality - fast_pca.verticality))) < 1e-5
    assert float(np.max(np.abs(pdal_pca.curvature - fast_pca.curvature))) < 1e-5
    assert float(np.max(np.abs(pdal_pca.normals - fast_pca.normals))) < 1e-5
