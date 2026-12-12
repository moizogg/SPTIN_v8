"""Ontology-aligned Jensen-Shannon Divergence (JSD) across heterogeneous experts."""

from __future__ import annotations

import numpy as np


def _binary_jsd(p1: np.ndarray, p2: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    q1 = np.stack([np.clip(p1, eps, 1.0 - eps), np.clip(1.0 - p1, eps, 1.0 - eps)], axis=1)
    q2 = np.stack([np.clip(p2, eps, 1.0 - eps), np.clip(1.0 - p2, eps, 1.0 - eps)], axis=1)
    m = 0.5 * (q1 + q2)
    kl1 = np.sum(q1 * np.log2(q1 / m), axis=1)
    kl2 = np.sum(q2 * np.log2(q2 / m), axis=1)
    return np.clip(0.5 * (kl1 + kl2), 0.0, 1.0)


def ontology_aligned_jsd(
    expert_probs_list: list[np.ndarray],
    competence_masks: list[np.ndarray],
    eps: float = 1e-9,
) -> np.ndarray:
    """Compute per-point normalized JSD in [0, 1] strictly over shared active expert supports."""
    if len(expert_probs_list) != len(competence_masks):
        raise ValueError("expert_probs_list and competence_masks must have the same length.")
    if not expert_probs_list:
        raise ValueError("At least one expert must be supplied.")

    n = len(expert_probs_list[0])
    num_experts = len(expert_probs_list)
    if num_experts < 2:
        return np.zeros(n, dtype=np.float32)

    max_jsd = np.zeros(n, dtype=np.float64)

    def _to_2d_mask(m_raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(m_raw, dtype=np.float64) > 0.0
        if arr.ndim == 1:
            return np.broadcast_to(arr[None, :], (n, len(arr)))
        return arr

    masks_2d = [_to_2d_mask(m) for m in competence_masks]

    for i in range(num_experts):
        pi = np.asarray(expert_probs_list[i], dtype=np.float64)
        mi = masks_2d[i]
        for j in range(i + 1, num_experts):
            pj = np.asarray(expert_probs_list[j], dtype=np.float64)
            mj = masks_2d[j]
            shared_2d = mi & mj
            counts = np.sum(shared_2d, axis=1)

            # 1-class shared support points (e.g. SMRF Terrain vs DALES Terrain)
            idx_1 = np.flatnonzero(counts == 1)
            if len(idx_1) > 0:
                c_idx = np.argmax(shared_2d[idx_1], axis=1)
                pair_1 = _binary_jsd(pi[idx_1, c_idx], pj[idx_1, c_idx], eps=eps)
                max_jsd[idx_1] = np.maximum(max_jsd[idx_1], pair_1)

            # Multi-class shared support points (group by identical active class signature)
            idx_multi = np.flatnonzero(counts >= 2)
            if len(idx_multi) > 0:
                sigs, inv = np.unique(shared_2d[idx_multi], axis=0, return_inverse=True)
                for s_id, shared_cols in enumerate(sigs):
                    pts_sub = idx_multi[inv == s_id]
                    sub_i = np.clip(pi[pts_sub][:, shared_cols], eps, 1.0)
                    sub_j = np.clip(pj[pts_sub][:, shared_cols], eps, 1.0)
                    rem_i = np.clip(1.0 - np.sum(sub_i, axis=1, keepdims=True), eps, 1.0)
                    rem_j = np.clip(1.0 - np.sum(sub_j, axis=1, keepdims=True), eps, 1.0)
                    qi = np.hstack([sub_i, rem_i])
                    qj = np.hstack([sub_j, rem_j])
                    qi = qi / np.sum(qi, axis=1, keepdims=True)
                    qj = qj / np.sum(qj, axis=1, keepdims=True)
                    m = 0.5 * (qi + qj)
                    kl_i = np.sum(qi * np.log2(qi / m), axis=1)
                    kl_j = np.sum(qj * np.log2(qj / m), axis=1)
                    pair_m = np.clip(0.5 * (kl_i + kl_j), 0.0, 1.0)
                    max_jsd[pts_sub] = np.maximum(max_jsd[pts_sub], pair_m)

    return np.clip(max_jsd, 0.0, 1.0).astype(np.float32)
