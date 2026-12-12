"""Exact full-resolution prediction restoration and core-box tile scattering."""

from __future__ import annotations

import numpy as np

from sptinvisualizer.models.tiling import TileSpec


class RestorationError(RuntimeError):
    """Raised when full-resolution inverse index mapping fails completeness or bijection."""


def restore_from_spt_indices(
    level1_probs: np.ndarray,
    super_index_l0_to_l1: np.ndarray,
    super_index_raw_to_l0: np.ndarray,
    official_full_res_pred: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exactly scatter level-1 superpoint probabilities to raw points via SPT inverse indices."""
    probs_l1 = np.asarray(level1_probs)
    s01 = np.asarray(super_index_l0_to_l1, dtype=np.int64)
    s_raw0 = np.asarray(super_index_raw_to_l0, dtype=np.int64)

    if probs_l1.ndim != 2:
        raise RestorationError(f"Expected 2D level1_probs, got shape {probs_l1.shape}")
    if s01.ndim != 1 or s_raw0.ndim != 1:
        raise RestorationError("super_index arrays must be 1D")

    if len(s01) == 0 or len(s_raw0) == 0:
        raise RestorationError("Empty super_index arrays cannot be restored")
    if int(np.min(s01)) < 0 or int(np.max(s01)) >= probs_l1.shape[0]:
        raise RestorationError("super_index_l0_to_l1 contains out-of-range level-1 index")
    if int(np.min(s_raw0)) < 0 or int(np.max(s_raw0)) >= len(s01):
        raise RestorationError("super_index_raw_to_l0 contains out-of-range level-0 voxel index")

    pred_l1 = np.argmax(probs_l1, axis=1).astype(np.uint8)
    full_pred = pred_l1[s01][s_raw0]
    full_probs = probs_l1[s01][s_raw0].astype(np.float16)

    if official_full_res_pred is not None:
        ref = np.asarray(official_full_res_pred, dtype=np.uint8)
        if not np.array_equal(full_pred, ref):
            diff_idx = np.flatnonzero(full_pred != ref)
            l1_idx = s01[s_raw0[diff_idx]]
            gap = np.abs(probs_l1[l1_idx, full_pred[diff_idx]] - probs_l1[l1_idx, ref[diff_idx]])
            max_gap = float(np.max(gap))
            if max_gap > 1e-4:
                raise RestorationError(
                    "Full-resolution argmax differs from official full_res_semantic_pred() output "
                    f"(mismatches={len(diff_idx)}, max_prob_gap={max_gap:.6f})"
                )
            full_pred = ref.copy()
    return full_probs, full_pred


class FullResRestorer:
    """Accumulator scattering tiled core predictions back into exact [0..N-1] LAS order."""

    def __init__(self, n_points: int, num_classes: int) -> None:
        self.n_points = int(n_points)
        self.num_classes = int(num_classes)
        self.probs = np.zeros((self.n_points, self.num_classes), dtype=np.float16)
        self.pred = np.full(self.n_points, -1, dtype=np.int16)
        self.assigned = np.zeros(self.n_points, dtype=bool)

    def scatter_tile(
        self,
        tile: TileSpec,
        tile_probs: np.ndarray,
        tile_pred: np.ndarray | None = None,
    ) -> None:
        """Scatter only core-cell points from a tile into the global [N, C] buffer."""
        probs_arr = np.asarray(tile_probs, dtype=np.float16)
        expected_shape = (len(tile.halo_indices), self.num_classes)
        if probs_arr.shape != expected_shape:
            raise RestorationError(
                f"Tile {tile.tile_id} probs shape mismatch: expected {expected_shape}, got {probs_arr.shape}"
            )
        if not np.all(np.isfinite(probs_arr)):
            raise RestorationError(f"Tile {tile.tile_id} contains non-finite probabilities")

        if tile_pred is not None:
            pred_arr = np.asarray(tile_pred, dtype=np.uint8)
            if pred_arr.shape != (len(tile.halo_indices),):
                raise RestorationError(
                    f"Tile {tile.tile_id} pred shape mismatch: got {pred_arr.shape}"
                )
        else:
            pred_arr = np.argmax(probs_arr, axis=1).astype(np.uint8)

        core_orig_idx = tile.halo_indices[tile.core_mask]
        if np.any(self.assigned[core_orig_idx]):
            raise RestorationError(
                f"Tile {tile.tile_id} attempts to overwrite already-assigned core indices"
            )

        self.probs[core_orig_idx] = probs_arr[tile.core_mask]
        self.pred[core_orig_idx] = pred_arr[tile.core_mask].astype(np.int16)
        self.assigned[core_orig_idx] = True

    def scatter_core(
        self,
        tile: TileSpec,
        core_probs: np.ndarray,
        core_pred: np.ndarray | None = None,
    ) -> None:
        """Scatter pre-sliced core-cell predictions into the global [N, C] buffer."""
        probs_arr = np.asarray(core_probs, dtype=np.float16)
        core_orig_idx = tile.halo_indices[tile.core_mask]
        expected_shape = (len(core_orig_idx), self.num_classes)
        if probs_arr.shape != expected_shape:
            raise RestorationError(
                f"Tile {tile.tile_id} core probs shape mismatch: expected {expected_shape}, got {probs_arr.shape}"
            )
        if not np.all(np.isfinite(probs_arr)):
            raise RestorationError(f"Tile {tile.tile_id} contains non-finite core probabilities")

        if core_pred is not None:
            pred_arr = np.asarray(core_pred, dtype=np.uint8)
            if pred_arr.shape != (len(core_orig_idx),):
                raise RestorationError(
                    f"Tile {tile.tile_id} core pred shape mismatch: got {pred_arr.shape}"
                )
        else:
            pred_arr = np.argmax(probs_arr, axis=1).astype(np.uint8)

        if np.any(self.assigned[core_orig_idx]):
            raise RestorationError(
                f"Tile {tile.tile_id} attempts to overwrite already-assigned core indices"
            )

        self.probs[core_orig_idx] = probs_arr
        self.pred[core_orig_idx] = pred_arr.astype(np.int16)
        self.assigned[core_orig_idx] = True

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        """Verify 100% coverage with zero -1 sentinels and return (probs [float16], pred [uint8])."""
        if not np.all(self.assigned) or np.any(self.pred == -1):
            missing = int(np.sum(~self.assigned))
            raise RestorationError(
                f"Full-resolution restoration incomplete: {missing}/{self.n_points} points unassigned"
            )
        return self.probs, self.pred.astype(np.uint8)
