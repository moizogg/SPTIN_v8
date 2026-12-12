"""Phase 5 unit tests: exact SPT inverse-index restoration and multi-tile scatter."""

from __future__ import annotations

import numpy as np
import pytest

from sptinvisualizer.models import (
    FullResRestorer,
    RestorationError,
    plan_halo_tiles,
    restore_from_spt_indices,
)


@pytest.mark.unit
def test_restore_from_spt_indices_exact_parity() -> None:
    """Verify 2-level inverse gather matches official full_res_semantic_pred() bit-for-bit."""
    rng = np.random.default_rng(11)
    n_l1 = 12
    n_l0 = 50
    n_raw = 200
    probs_l1 = rng.dirichlet(np.ones(8), size=n_l1).astype(np.float32)
    s01 = rng.integers(0, n_l1, size=n_l0, dtype=np.int64)
    s_raw0 = rng.integers(0, n_l0, size=n_raw, dtype=np.int64)

    official_pred = np.argmax(probs_l1, axis=1)[s01][s_raw0].astype(np.uint8)
    full_probs, full_pred = restore_from_spt_indices(
        probs_l1, s01, s_raw0, official_full_res_pred=official_pred
    )
    assert full_probs.shape == (n_raw, 8)
    assert full_probs.dtype == np.float16
    assert np.array_equal(full_pred, official_pred)


@pytest.mark.unit
def test_full_res_restorer_multi_tile_bijection() -> None:
    """Verify FullResRestorer scatters overlapping halo tiles 1-to-1 with zero boundary bleed."""
    rng = np.random.default_rng(19)
    n = 400
    xy = rng.uniform(0.0, 220.0, size=(n, 2))
    true_probs = rng.dirichlet(np.ones(8), size=n).astype(np.float16)

    tiles = plan_halo_tiles(xy, tile_size_m=100.0, halo_m=20.0)
    restorer = FullResRestorer(n_points=n, num_classes=8)

    for tile in tiles:
        # Deliberately corrupt halo (non-core) probabilities to prove halo points never leak into core!
        tile_probs = true_probs[tile.halo_indices].copy()
        tile_probs[~tile.core_mask] = np.float16(0.125)
        restorer.scatter_tile(tile, tile_probs)

    out_probs, out_pred = restorer.finalize()
    assert out_probs.shape == (n, 8)
    assert np.array_equal(out_probs, true_probs)
    assert np.array_equal(out_pred, np.argmax(true_probs, axis=1).astype(np.uint8))


@pytest.mark.unit
def test_full_res_restorer_rejects_missing_points_and_double_writes() -> None:
    """Restorer fails loudly on missing points (-1 sentinels) or duplicate core assignment."""
    xy = np.array([[10.0, 10.0], [150.0, 150.0]], dtype=np.float64)
    tiles = plan_halo_tiles(xy, tile_size_m=100.0, halo_m=10.0)
    assert len(tiles) == 2

    restorer = FullResRestorer(n_points=2, num_classes=8)
    tile0_probs = np.eye(8, dtype=np.float16)[: len(tiles[0].halo_indices)]
    restorer.scatter_tile(tiles[0], tile0_probs)

    with pytest.raises(RestorationError, match="incomplete"):
        restorer.finalize()

    with pytest.raises(RestorationError, match="overwrite already-assigned"):
        restorer.scatter_tile(tiles[0], tile0_probs)


@pytest.mark.unit
def test_restore_from_spt_indices_handles_fp16_tie_but_rejects_index_error() -> None:
    """Near-exact float16 ties pass matching official pred; genuine mismatches raise RestorationError."""
    probs_l1 = np.array(
        [
            [0.01, 0.49995, 0.49995, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.90, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    s01 = np.array([0, 1], dtype=np.int64)
    s_raw0 = np.array([0, 0, 1], dtype=np.int64)

    # Simulate official full_res_semantic_pred choosing class 2 on exact float32 tie at L1=0
    official_tie_pred = np.array([2, 2, 0], dtype=np.uint8)
    full_probs, full_pred = restore_from_spt_indices(
        probs_l1, s01, s_raw0, official_full_res_pred=official_tie_pred
    )
    assert full_probs.dtype == np.float16
    assert np.array_equal(full_pred, official_tie_pred)

    # Genuine mismatch (class 1 vs 0 at L1=1 with gap 0.80) must fail loudly
    bad_official = np.array([2, 2, 1], dtype=np.uint8)
    with pytest.raises(RestorationError, match="max_prob_gap="):
        restore_from_spt_indices(probs_l1, s01, s_raw0, official_full_res_pred=bad_official)
