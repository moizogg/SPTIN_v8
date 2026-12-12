"""Post-hoc temperature scaling calibration and ECE evaluation on labeled validation splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


def _probs_to_log_probs(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    return np.log(p)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over valid labeled samples (y_true >= 0)."""
    y = np.asarray(y_true, dtype=np.int64)
    valid = y >= 0
    if not np.any(valid):
        raise ValueError("Cannot compute ECE without valid labeled samples (y_true >= 0).")

    p = np.asarray(probs[valid], dtype=np.float64)
    yv = y[valid]
    confs = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    accs = (preds == yv).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(yv))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (float(cnt) / n) * abs(float(np.mean(accs[in_bin])) - float(np.mean(confs[in_bin])))
    return float(ece)


@dataclass
class TemperatureScaler:
    """Scalar temperature scaling T > 0 fitted strictly on labeled validation data."""

    temperature: float = 1.0
    fitted: bool = False
    nll_before: float | None = None
    nll_after: float | None = None
    ece_before: float | None = None
    ece_after: float | None = None

    def fit(
        self,
        logits_or_probs: np.ndarray,
        y_true: np.ndarray | None,
        *,
        from_logits: bool = False,
    ) -> "TemperatureScaler":
        """Fit scalar temperature T > 0 minimizing NLL on labeled validation split."""
        if y_true is None:
            raise ValueError("Cannot fit temperature calibration without labeled validation data.")
        y = np.asarray(y_true, dtype=np.int64)
        valid = y >= 0
        if int(np.sum(valid)) < 10:
            raise ValueError(
                f"Cannot fit temperature calibration with fewer than 10 labeled samples (got {int(np.sum(valid))})."
            )

        raw = np.asarray(logits_or_probs[valid], dtype=np.float64)
        logits = raw if from_logits else _probs_to_log_probs(raw)
        yv = y[valid]
        idx = np.arange(len(yv))

        def nll(temp: float) -> float:
            scaled = _softmax(logits / temp)
            p_true = np.clip(scaled[idx, yv], 1e-12, 1.0)
            return float(-np.mean(np.log(p_true)))

        probs_before = _softmax(logits)
        self.nll_before = nll(1.0)
        self.ece_before = compute_ece(probs_before, yv)

        res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = float(res.x)
        self.fitted = True
        probs_after = _softmax(logits / self.temperature)
        self.nll_after = nll(self.temperature)
        self.ece_after = compute_ece(probs_after, yv)
        return self

    def transform(
        self,
        logits_or_probs: np.ndarray,
        *,
        from_logits: bool = False,
    ) -> np.ndarray:
        """Apply temperature scaling to logits or probability vectors."""
        raw = np.asarray(logits_or_probs, dtype=np.float64)
        logits = raw if from_logits else _probs_to_log_probs(raw)
        return _softmax(logits / max(self.temperature, 1e-6)).astype(np.float32)
