"""Dual-tier point-level, parent-vs-child ontology, and object-level validation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

TERRAIN_PARENT_CLASSES = {2, 11}
SUPPORT_PARENT_CLASSES = {15, 64}


def _prf_iou(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "iou": iou, "support": int(tp + fn)}


def evaluate_point_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute per-class, macro, and parent-level metrics strictly on labeled reference points."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")

    mask = np.ones(len(yt), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    mask = mask & (yt >= 0)
    if not np.any(mask):
        raise ValueError("Cannot report model accuracy without valid reference labels.")

    yt_v = yt[mask]
    yp_v = yp[mask]
    classes = sorted({int(c) for c in np.unique(np.concatenate([yt_v, yp_v]))})

    per_class: dict[int, dict[str, float]] = {}
    ious: list[float] = []
    f1s: list[float] = []
    for c in classes:
        tp = int(np.sum((yt_v == c) & (yp_v == c)))
        fp = int(np.sum((yt_v != c) & (yp_v == c)))
        fn = int(np.sum((yt_v == c) & (yp_v != c)))
        metrics = _prf_iou(tp, fp, fn)
        per_class[c] = metrics
        if metrics["support"] > 0:
            ious.append(metrics["iou"])
            f1s.append(metrics["f1"])

    idx_map = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for t_val, p_val in zip(yt_v, yp_v):
        cm[idx_map[int(t_val)], idx_map[int(p_val)]] += 1

    # Parent-level metrics (Terrain surface {2,11} & Support structure {15,64})
    parent_metrics: dict[str, dict[str, float]] = {}
    for pname, pset in (
        ("Terrain surface", TERRAIN_PARENT_CLASSES),
        ("Support structure", SUPPORT_PARENT_CLASSES),
    ):
        t_p = np.isin(yt_v, list(pset))
        p_p = np.isin(yp_v, list(pset))
        parent_metrics[pname] = _prf_iou(
            int(np.sum(t_p & p_p)),
            int(np.sum((~t_p) & p_p)),
            int(np.sum(t_p & (~p_p))),
        )

    return {
        "labeled_count": int(len(yt_v)),
        "overall_accuracy": float(np.mean(yt_v == yp_v)),
        "macro_miou": float(np.mean(ious)) if ious else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "per_class": per_class,
        "parent_metrics": parent_metrics,
        "confusion_classes": classes,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_ground_sithole_vosselman(
    y_true_ground: np.ndarray,
    y_pred_ground: np.ndarray,
) -> dict[str, float]:
    """Compute Sithole & Vosselman (2004) Type I (omission), Type II (commission), and Total Error."""
    yt = np.asarray(y_true_ground, dtype=bool)
    yp = np.asarray(y_pred_ground, dtype=bool)
    if yt.shape != yp.shape or len(yt) == 0:
        raise ValueError("Invalid non-matching or empty ground label arrays.")

    n_gt_gnd = int(np.sum(yt))
    n_gt_obj = int(np.sum(~yt))
    omission = int(np.sum(yt & (~yp)))
    commission = int(np.sum((~yt) & yp))

    type1 = float(omission / n_gt_gnd) if n_gt_gnd > 0 else 0.0
    type2 = float(commission / n_gt_obj) if n_gt_obj > 0 else 0.0
    total_err = float((omission + commission) / len(yt))
    return {
        "type1_omission": type1,
        "type2_commission": type2,
        "total_error": total_err,
    }


def evaluate_building_objects_rutzinger(
    gt_obj_ids: np.ndarray,
    pred_obj_ids: np.ndarray,
    *,
    overlap_thresh: float = 0.50,
) -> dict[str, float]:
    """Compute Rutzinger et al. (2009) building object Completeness, Correctness, and Quality."""
    gt = np.asarray(gt_obj_ids, dtype=np.int64)
    pr = np.asarray(pred_obj_ids, dtype=np.int64)
    gt_ids = [int(i) for i in np.unique(gt) if i > 0]
    pr_ids = [int(i) for i in np.unique(pr) if i > 0]

    if not gt_ids:
        raise ValueError("Cannot evaluate building objects without positive ground-truth object IDs.")

    matched_gt = 0
    matched_pr: set[int] = set()
    for gid in gt_ids:
        g_mask = gt == gid
        g_cnt = int(np.sum(g_mask))
        best_iou = 0.0
        best_pid = -1
        for pid in pr_ids:
            p_mask = pr == pid
            inter = int(np.sum(g_mask & p_mask))
            if inter == 0:
                continue
            union = int(np.sum(g_mask | p_mask))
            iou = float(inter / union) if union > 0 else 0.0
            if iou > best_iou:
                best_iou = iou
                best_pid = pid
        if best_iou >= overlap_thresh and best_pid > 0:
            matched_gt += 1
            matched_pr.add(best_pid)

    tp = matched_gt
    fn = len(gt_ids) - matched_gt
    fp = len(pr_ids) - len(matched_pr)
    comp = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    corr = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    qual = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    return {"completeness": comp, "correctness": corr, "quality": qual, "gt_objects": len(gt_ids), "pred_objects": len(pr_ids)}


def evaluate_support_centroids(
    gt_centroids_xy: np.ndarray,
    pred_centroids_xy: np.ndarray,
    *,
    radius_m: float = 1.0,
) -> dict[str, float]:
    """Compute object-level P/R/F1 and mean centroid error (m) within matching radius."""
    gt = np.asarray(gt_centroids_xy, dtype=np.float64)
    pr = np.asarray(pred_centroids_xy, dtype=np.float64)
    if len(gt) == 0:
        raise ValueError("Cannot evaluate support centroids without ground-truth positions.")
    if len(pr) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_centroid_error_m": float("nan")}

    tree = cKDTree(pr)
    dists, idx = tree.query(gt)
    matched_pr: set[int] = set()
    errors: list[float] = []
    for d, p_idx in zip(dists, idx):
        if float(d) <= radius_m and int(p_idx) not in matched_pr:
            matched_pr.add(int(p_idx))
            errors.append(float(d))

    tp = len(matched_pr)
    fp = len(pr) - tp
    fn = len(gt) - tp
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "mean_centroid_error_m": float(np.mean(errors)) if errors else float("nan"),
    }


def evaluate_risk_coverage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    disagreement: np.ndarray,
    *,
    thresholds: tuple[float, ...] = (0.30, 0.50, 0.70, 0.85),
) -> list[dict[str, float]]:
    """Compute retained-point accuracy across abstention confidence cutoffs."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    conf = np.asarray(confidence, dtype=np.float32)
    dis = np.asarray(disagreement, dtype=np.float32)
    valid = yt >= 0
    if not np.any(valid):
        raise ValueError("Cannot compute risk-coverage curve without labeled reference points.")

    yt_v, yp_v, conf_v, dis_v = yt[valid], yp[valid], conf[valid], dis[valid]
    curve: list[dict[str, float]] = []
    for tau in thresholds:
        keep = (conf_v >= tau) & (dis_v <= 0.40) & (yp_v != 1)
        cov = float(np.mean(keep))
        acc = float(np.mean(yt_v[keep] == yp_v[keep])) if np.any(keep) else float("nan")
        curve.append({"tau_conf": float(tau), "coverage": cov, "retained_accuracy": acc})
    return curve
