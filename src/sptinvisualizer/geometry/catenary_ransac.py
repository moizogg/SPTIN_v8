"""3D Catenary RANSAC for sparse-ALS conductor and guard-wire extraction (Dalitz et al., 2026)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from sptinvisualizer.config.schema import GeometryConfig


def _eval_catenary_z(s: np.ndarray, a: float, s0: float, z0: float) -> np.ndarray:
    """Numerically stable catenary evaluation z(s) = z0 + a*cosh((s - s0)/a)."""
    u = np.clip((s - s0) / (2.0 * a), -20.0, 20.0)
    # Using cosh(2u) - 1 = 2 * sinh^2(u) avoids cancellation at large a
    return (z0 + a) + 2.0 * a * (np.sinh(u) ** 2)


@dataclass
class CatenaryModel:
    """Validated vertical-plane 3D catenary curve model for one wire."""

    wire_id: int
    wire_class: int
    anchor_xy: tuple[float, float]
    direction_xy: tuple[float, float]
    a: float
    s0: float
    z0: float
    s_min: float
    s_max: float
    endpoint_a_xyz: tuple[float, float, float]
    endpoint_b_xyz: tuple[float, float, float]
    inlier_indices: np.ndarray
    rmse_m: float
    continuity_ratio: float
    plane_normal_z: float = 0.0

    @property
    def span_length_m(self) -> float:
        return float(self.s_max - self.s_min)

    def evaluate_xyz(self, s_vals: np.ndarray) -> np.ndarray:
        """Evaluate 3D coordinates along the catenary at longitudinal coordinates s_vals."""
        s = np.asarray(s_vals, dtype=np.float64)
        ax, ay = self.anchor_xy
        ux, uy = self.direction_xy
        x = ax + s * ux
        y = ay + s * uy
        z = _eval_catenary_z(s, self.a, self.s0, self.z0)
        return np.column_stack([x, y, z])

    def point_distances(self, pts_xyz: np.ndarray) -> np.ndarray:
        """Compute Euclidean 3D distance approximation sqrt(d_perp^2 + dz^2) to the curve."""
        ax, ay = self.anchor_xy
        ux, uy = self.direction_xy
        dx = pts_xyz[:, 0] - ax
        dy = pts_xyz[:, 1] - ay
        s = dx * ux + dy * uy
        d_perp = np.abs(-dx * uy + dy * ux)
        z_pred = _eval_catenary_z(s, self.a, self.s0, self.z0)
        dz = pts_xyz[:, 2] - z_pred
        return np.sqrt(d_perp * d_perp + dz * dz)


def fit_catenary_1d(
    s: np.ndarray,
    z: np.ndarray,
    *,
    a_min: float = 5.0,
    a_max: float = 50000.0,
) -> tuple[float, float, float] | None:
    """Fit z(s) = z0 + a*cosh((s-s0)/a) via parabolic check + bounded nonlinear least squares."""
    if len(s) < 3 or (np.max(s) - np.min(s)) < 1.0:
        return None

    s_mean = float(np.mean(s))
    u = s - s_mean
    try:
        c2, c1, c0 = np.polyfit(u, z, deg=2)
    except np.linalg.LinAlgError:
        return None

    # Physical hanging wire must sag upward-concave (c2 > 0)
    if not np.isfinite(c2) or c2 <= 1e-9:
        return None

    a_init = float(np.clip(1.0 / (2.0 * c2), a_min, a_max))
    s0_init = float(s_mean - c1 / (2.0 * c2))
    z_min_init = float(c0 - (c1 * c1) / (4.0 * c2))
    # Clamp s0_init to prevent extreme exponential overflow on outlier triplets
    span = max(float(np.max(s) - np.min(s)), 1.0)
    s0_low = float(np.min(s) - 5.0 * span)
    s0_high = float(np.max(s) + 5.0 * span)
    s0_init = float(np.clip(s0_init, s0_low, s0_high))

    def residuals(params: np.ndarray) -> np.ndarray:
        a_p, s0_p, zmin_p = params
        arg = np.clip((s - s0_p) / (2.0 * a_p), -20.0, 20.0)
        return (zmin_p + 2.0 * a_p * (np.sinh(arg) ** 2)) - z

    try:
        res = least_squares(
            residuals,
            x0=np.array([a_init, s0_init, z_min_init], dtype=np.float64),
            bounds=(
                np.array([a_min, s0_low, float(np.min(z)) - 200.0], dtype=np.float64),
                np.array([a_max, s0_high, float(np.max(z)) + 50.0], dtype=np.float64),
            ),
            loss="soft_l1",
            f_scale=0.25,
            max_nfev=60,
        )
    except ValueError:
        return None

    if not res.success:
        return None

    a_fit, s0_fit, zmin_fit = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
    z0_fit = zmin_fit - a_fit
    if not (a_min <= a_fit <= a_max and np.isfinite(z0_fit)):
        return None
    return a_fit, s0_fit, z0_fit


def _propose_planes(
    pts_xy: np.ndarray,
    span_hints: list[tuple[tuple[float, float], tuple[float, float]]] | None,
    rng: np.random.Generator,
    max_pair_proposals: int,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    planes: list[tuple[tuple[float, float], tuple[float, float]]] = []
    if span_hints:
        planes.extend(span_hints)

    m = len(pts_xy)
    if m < 2:
        return planes

    for _ in range(max_pair_proposals):
        i, j = rng.choice(m, size=2, replace=False)
        dx = float(pts_xy[j, 0] - pts_xy[i, 0])
        dy = float(pts_xy[j, 1] - pts_xy[i, 1])
        dist = float(np.hypot(dx, dy))
        if dist < 3.0:
            continue
        ux, uy = dx / dist, dy / dist
        if ux < 0 or (abs(ux) < 1e-9 and uy < 0):
            ux, uy = -ux, -uy
        planes.append(((float(pts_xy[i, 0]), float(pts_xy[i, 1])), (ux, uy)))
    return planes


def extract_catenaries_ransac(
    candidate_xyz: np.ndarray,
    cfg: GeometryConfig,
    *,
    span_hints: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
    min_span_m: float = 5.0,
    max_iters_per_wire: int = 180,
    max_wires: int = 128,
    seed: int = 42,
) -> list[CatenaryModel]:
    """Iteratively extract vertical-plane 3D catenary wires from elevated candidate points."""
    pts = np.asarray(candidate_xyz, dtype=np.float64)
    n = len(pts)
    if n < cfg.catenary_min_inliers:
        return []

    rng = np.random.default_rng(seed)
    remaining = np.ones(n, dtype=bool)
    extracted: list[CatenaryModel] = []
    delta = float(cfg.catenary_delta_m)
    min_inliers = int(cfg.catenary_min_inliers)

    for _ in range(max_wires):
        rem_idx = np.flatnonzero(remaining)
        if len(rem_idx) < min_inliers:
            break

        rem_pts = pts[rem_idx]
        planes = _propose_planes(rem_pts[:, :2], span_hints, rng, max_pair_proposals=max_iters_per_wire)
        if not planes:
            break

        best_score = -1.0
        best_model: CatenaryModel | None = None
        best_rem_inliers: np.ndarray | None = None

        for anchor_xy, dir_xy in planes:
            ax, ay = anchor_xy
            ux, uy = dir_xy
            dx = rem_pts[:, 0] - ax
            dy = rem_pts[:, 1] - ay
            d_perp = np.abs(-dx * uy + dy * ux)
            strip_local = np.flatnonzero(d_perp <= delta)
            if len(strip_local) < min_inliers:
                continue

            s_strip = dx[strip_local] * ux + dy[strip_local] * uy
            z_strip = rem_pts[strip_local, 2]
            if (float(np.max(s_strip)) - float(np.min(s_strip))) < min_span_m:
                continue

            # Sample 3 spread points along the strip (low, mid, high quantiles) or random triplets
            order = np.argsort(s_strip)
            n_strip = len(s_strip)
            triplet_sets = [
                np.array([order[0], order[n_strip // 2], order[-1]]),
            ]
            for _t in range(4):
                triplet_sets.append(rng.choice(n_strip, size=3, replace=False))

            for tri in triplet_sets:
                s_tri = s_strip[tri]
                if (float(np.max(s_tri)) - float(np.min(s_tri))) < 3.0:
                    continue
                fitted = fit_catenary_1d(
                    s_tri,
                    z_strip[tri],
                    a_min=cfg.catenary_min_sag_a_m,
                    a_max=cfg.catenary_max_sag_a_m,
                )
                if fitted is None:
                    continue
                a_f, s0_f, z0_f = fitted

                z_pred = _eval_catenary_z(s_strip, a_f, s0_f, z0_f)
                dist_3d = np.sqrt(d_perp[strip_local] ** 2 + (z_strip - z_pred) ** 2)
                in_local = strip_local[dist_3d <= delta]
                if len(in_local) < min_inliers:
                    continue

                # Refit on all initial inliers
                s_in = dx[in_local] * ux + dy[in_local] * uy
                z_in = rem_pts[in_local, 2]
                refined = fit_catenary_1d(
                    s_in,
                    z_in,
                    a_min=cfg.catenary_min_sag_a_m,
                    a_max=cfg.catenary_max_sag_a_m,
                )
                if refined is None:
                    continue
                a_r, s0_r, z0_r = refined

                z_pred_all = _eval_catenary_z(s_strip, a_r, s0_r, z0_r)
                dist_all = np.sqrt(d_perp[strip_local] ** 2 + (z_strip - z_pred_all) ** 2)
                final_mask = dist_all <= delta
                final_local = strip_local[final_mask]
                if len(final_local) < min_inliers:
                    continue

                s_final = dx[final_local] * ux + dy[final_local] * uy
                s_min = float(np.min(s_final))
                s_max = float(np.max(s_final))
                span_len = s_max - s_min
                if span_len < min_span_m:
                    continue

                errs = dist_all[final_mask]
                rmse = float(np.sqrt(np.mean(errs * errs)))
                if rmse > delta * 0.75:
                    continue

                # Reject wide planar sheets: lateral RMS must stay thin
                lat_rms = float(np.sqrt(np.mean(d_perp[final_local] ** 2)))
                if lat_rms > delta * 0.65:
                    continue

                # Score balances inlier count and low RMSE
                score = float(len(final_local)) - 2.0 * rmse
                if score > best_score:
                    best_score = score
                    best_rem_inliers = rem_idx[final_local]
                    n_bins = max(1, int(np.ceil(span_len / 2.0)))
                    occupied = len(np.unique(np.floor((s_final - s_min) / 2.0).astype(np.int64)))
                    cont = min(1.0, float(occupied) / float(n_bins))
                    za = float(_eval_catenary_z(np.array([s_min]), a_r, s0_r, z0_r)[0])
                    zb = float(_eval_catenary_z(np.array([s_max]), a_r, s0_r, z0_r)[0])
                    best_model = CatenaryModel(
                        wire_id=len(extracted) + 1,
                        wire_class=14,
                        anchor_xy=anchor_xy,
                        direction_xy=dir_xy,
                        a=a_r,
                        s0=s0_r,
                        z0=z0_r,
                        s_min=s_min,
                        s_max=s_max,
                        endpoint_a_xyz=(ax + s_min * ux, ay + s_min * uy, za),
                        endpoint_b_xyz=(ax + s_max * ux, ay + s_max * uy, zb),
                        inlier_indices=best_rem_inliers,
                        rmse_m=rmse,
                        continuity_ratio=cont,
                        plane_normal_z=0.0,
                    )

        if best_model is None or best_rem_inliers is None:
            break
        if abs(best_model.plane_normal_z) > cfg.catenary_max_nz:
            raise AssertionError("Vertical plane normal_z constraint violated")
        extracted.append(best_model)
        remaining[best_rem_inliers] = False

    return extracted
