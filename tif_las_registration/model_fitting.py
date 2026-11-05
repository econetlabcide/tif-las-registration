"""
Fitting and selection of the transformation model (Stages D, 11, 12, 14, 15).

Several models of increasing complexity are fitted to the correspondences
(x_las, y_las) -> (x_tif, y_tif) obtained in feature_matching.py, and
evaluated on a VALIDATION set separate from the training set (Stage 14: a
model is never evaluated with the same points that fitted it). The
simplest model whose validation accuracy is adequate is selected, not the
one with the lowest training error (Stage 15: avoid overfitting).

All the models are GLOBAL transformations (affine at most). No non-rigid
fit (TPS, piecewise-affine, etc.) is offered here: that is evaluated
separately, only if the per-tile spatial consistency analysis
(regional_consistency.py) shows real evidence of local deformation, as
the user requested. We do not want to deform the LAS geometry without a
measurable reason to do so.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import cv2
import numpy as np


@dataclasses.dataclass
class FittedModel:
    name: str
    n_dof: int
    matrix: np.ndarray   # 2x3, such that [x_tif,y_tif] = matrix @ [x_las,y_las,1]
    dx: float
    dy: float
    rotation_deg: float
    scale: float
    n_train_inliers: int
    n_train_total: int

    def apply(self, xy: np.ndarray) -> np.ndarray:
        # Equivalent to matrix @ [x, y, 1]^T but WITHOUT building the
        # homogeneous matrix (N x 3) or its transpose: with hundreds of
        # millions of points that was several GB of unnecessary RAM.
        return xy @ self.matrix[:, :2].T + self.matrix[:, 2]


def effective_translation(M: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """Net shift undergone by the point `pivot` when M is applied.

    M[0,2]/M[1,2] are the translation coefficients of the matrix when the
    rotation/scale part is applied about the coordinate ORIGIN (0,0). With
    UTM coordinates (values ~10^5-10^7), even a rotation of a fraction of
    a degree about (0,0) requires a gigantic M[0,2]/M[1,2] just to
    compensate for the "lever arm" of that distance to the origin —
    mathematically correct (the transformation itself is exact), but
    useless as a reportable figure for "how far the cloud has moved". Here
    the real net shift of a local reference point (`pivot`, normally the
    centroid of the correspondences used) is computed, which is the
    physically interpretable quantity and comparable across models.
    """
    pivot = np.asarray(pivot, dtype=np.float64)
    transformed = M[:, :2] @ pivot + M[:, 2]
    return transformed - pivot


def _matrix_to_params(M: np.ndarray, pivot: np.ndarray = None) -> tuple:
    a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    scale = float(np.sqrt(a * a + c * c))
    rotation_deg = float(np.degrees(np.arctan2(c, a)))
    if pivot is None:
        dx, dy = M[0, 2], M[1, 2]
    else:
        dx, dy = effective_translation(M, pivot)
    return float(dx), float(dy), rotation_deg, scale


def fit_translation(xy_las: np.ndarray, xy_tif: np.ndarray,
                     mad_thresh: float = 3.0) -> FittedModel:
    """Robust translation: median of the residuals, with a MAD trim to
    discard gross outliers before the final median."""
    diffs = xy_tif - xy_las
    med = np.median(diffs, axis=0)
    resid = np.linalg.norm(diffs - med, axis=1)
    mad = np.median(np.abs(resid - np.median(resid))) + 1e-9
    keep = resid <= mad_thresh * 1.4826 * mad
    if keep.sum() < 3:
        keep = np.ones(len(diffs), dtype=bool)
    med_final = np.median(diffs[keep], axis=0)
    M = np.array([[1, 0, med_final[0]], [0, 1, med_final[1]]], dtype=np.float64)
    pivot = xy_las.mean(axis=0)
    dx, dy, rot, scale = _matrix_to_params(M, pivot)
    return FittedModel("traslacion", 2, M, dx, dy, rot, scale,
                        int(keep.sum()), len(diffs))


def _kabsch_umeyama(src: np.ndarray, dst: np.ndarray, allow_scale: bool) -> np.ndarray:
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (dst_c.T @ src_c) / len(src)
    U, S, Vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, d])
    R = U @ D @ Vt

    if allow_scale:
        var_src = (src_c ** 2).sum() / len(src)
        scale = np.trace(np.diag(S) @ D) / var_src if var_src > 1e-12 else 1.0
    else:
        scale = 1.0

    t = mu_dst - scale * (R @ mu_src)
    M = np.zeros((2, 3))
    M[:2, :2] = scale * R
    M[:, 2] = t
    return M


def fit_rigid_or_similarity(xy_las: np.ndarray, xy_tif: np.ndarray, allow_scale: bool,
                             ransac_thresh_px_m: float, n_iters: int = 3000,
                             rng: Optional[np.random.Generator] = None) -> FittedModel:
    """Manual RANSAC over Kabsch/Umeyama (rigid or similarity): minimal
    pairs (2 points) are sampled, fitted, inliers are counted, the best
    consensus is kept, and it is refitted with all the inliers.
    """
    rng = rng or np.random.default_rng(0)
    n = len(xy_las)
    if n < 2:
        raise ValueError("At least 2 correspondences are needed.")

    best_inliers = None
    best_count = -1
    for _ in range(n_iters):
        idx = rng.choice(n, size=2, replace=False)
        try:
            M = _kabsch_umeyama(xy_las[idx], xy_tif[idx], allow_scale)
        except np.linalg.LinAlgError:
            continue
        pred = (M @ np.concatenate([xy_las, np.ones((n, 1))], axis=1).T).T
        resid = np.linalg.norm(pred - xy_tif, axis=1)
        inliers = resid <= ransac_thresh_px_m
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < 2:
        best_inliers = np.ones(n, dtype=bool)

    M_final = _kabsch_umeyama(xy_las[best_inliers], xy_tif[best_inliers], allow_scale)
    pivot = xy_las.mean(axis=0)
    dx, dy, rot, scale = _matrix_to_params(M_final, pivot)
    name = "similitud" if allow_scale else "rigido"
    dof = 4 if allow_scale else 3
    return FittedModel(name, dof, M_final, dx, dy, rot, scale,
                        int(best_inliers.sum()), n)


def fit_affine(xy_las: np.ndarray, xy_tif: np.ndarray,
               ransac_thresh_px_m: float) -> FittedModel:
    src = xy_las.astype(np.float32).reshape(-1, 1, 2)
    dst = xy_tif.astype(np.float32).reshape(-1, 1, 2)
    M, inlier_mask = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                           ransacReprojThreshold=ransac_thresh_px_m,
                                           maxIters=5000, confidence=0.995)
    if M is None:
        raise RuntimeError("Could not fit an affine model (possibly too few "
                            "correspondences, or too noisy).")
    n_inliers = int(inlier_mask.sum()) if inlier_mask is not None else len(xy_las)
    pivot = xy_las.mean(axis=0)
    dx, dy, rot, scale = _matrix_to_params(M, pivot)
    return FittedModel("afin", 6, M, dx, dy, rot, scale, n_inliers, len(xy_las))


@dataclasses.dataclass
class ValidationMetrics:
    rmse_m: float
    mae_m: float
    median_m: float
    p95_m: float
    max_m: float
    rmse_x_m: float
    rmse_y_m: float
    n_val: int

    def rmse_px(self, gsd: float) -> float:
        return self.rmse_m / gsd


def evaluate(model: FittedModel, xy_las_val: np.ndarray, xy_tif_val: np.ndarray) -> ValidationMetrics:
    pred = model.apply(xy_las_val)
    diff = pred - xy_tif_val
    err = np.linalg.norm(diff, axis=1)
    return ValidationMetrics(
        rmse_m=float(np.sqrt(np.mean(err ** 2))),
        mae_m=float(np.mean(err)),
        median_m=float(np.median(err)),
        p95_m=float(np.percentile(err, 95)) if len(err) > 0 else float("nan"),
        max_m=float(err.max()) if len(err) > 0 else float("nan"),
        rmse_x_m=float(np.sqrt(np.mean(diff[:, 0] ** 2))),
        rmse_y_m=float(np.sqrt(np.mean(diff[:, 1] ** 2))),
        n_val=len(err),
    )


@dataclasses.dataclass
class OutlierRejectionResult:
    keep_mask: np.ndarray          # (N,) bool over the input array
    n_total: int
    n_rejected: int
    threshold_used_m: float
    rejected_xy_tif: np.ndarray    # positions (world, TIF space) of the rejected ones, so they can be plotted


def reject_gross_outliers(xy_las: np.ndarray, xy_tif: np.ndarray,
                           mad_thresh: float = 5.0,
                           min_abs_threshold_m: float = 1.0,
                           max_abs_threshold_m: Optional[float] = None) -> OutlierRejectionResult:
    """Rejection of GROSS outliers over the COMPLETE set of pooled
    correspondences (before splitting into train/val and before fitting
    any model with more than 2 degrees of freedom).

    Why this function exists: the robust fit (RANSAC / MAD trimming) that
    fit_translation/fit_rigid_or_similarity/fit_affine already did only
    affects the model PARAMETERS — it never cleaned the dataset itself,
    so the validation metrics (RMSE, P95) were still computed on the
    ORIGINAL, contaminated pool. In a real run this was seen very
    clearly: 4 different models converged to the same dx≈0.22 m (evidence
    that the fit itself was good), but the validation RMSE came out at
    10+ m because a handful of correspondences (probably ORB false
    positives in areas of branching, repetitive paths) had an error of
    tens of metres and nobody removed them before measuring.

    Strategy: a robust translation by MEDIAN (not sensitive to outliers,
    unlike a mean or a 2-point RANSAC) is fitted over the WHOLE pool, the
    residual of each point with respect to it is computed, and any point
    whose residual exceeds `mad_thresh` MAD deviations above the median
    of residuals is discarded (with an absolute floor
    `min_abs_threshold_m` to avoid being too aggressive when the pool is
    already very clean and the MAD is tiny). It is explicitly reported how
    many points have been discarded and where they were, instead of
    hiding it.
    """
    diffs = xy_tif - xy_las
    med = np.median(diffs, axis=0)
    resid = np.linalg.norm(diffs - med, axis=1)
    med_resid = np.median(resid)
    mad = np.median(np.abs(resid - med_resid)) + 1e-9
    threshold_m = max(min_abs_threshold_m, med_resid + mad_thresh * 1.4826 * mad)
    if max_abs_threshold_m is not None:
        # Optional absolute cap: no residual larger than this is accepted as
        # a valid correspondence, even if the MAD of the pool is large.
        threshold_m = min(threshold_m, max_abs_threshold_m)
    keep_mask = resid <= threshold_m

    return OutlierRejectionResult(
        keep_mask=keep_mask,
        n_total=len(diffs),
        n_rejected=int((~keep_mask).sum()),
        threshold_used_m=float(threshold_m),
        rejected_xy_tif=xy_tif[~keep_mask],
    )


def train_val_split(xy_tif: np.ndarray, xy_las: np.ndarray, tile_ids: np.ndarray,
                     val_fraction: float = 0.3, seed: int = 0):
    """Split stratified by tile: each tile contributes points to train AND
    to validation (when it has enough), so that validation covers the
    whole plot and not just one region (Stage 14)."""
    rng = np.random.default_rng(seed)
    train_mask = np.zeros(len(xy_tif), dtype=bool)
    val_mask = np.zeros(len(xy_tif), dtype=bool)

    for tid in np.unique(tile_ids):
        idx = np.where(tile_ids == tid)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_fraction))) if len(idx) >= 3 else 0
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]
        val_mask[val_idx] = True
        train_mask[train_idx] = True

    return train_mask, val_mask


def select_best_model(models_and_metrics: list, complexity_tolerance: float = 1.25,
                       absolute_good_enough_m: Optional[float] = None):
    """models_and_metrics: list of (FittedModel, ValidationMetrics),
    ALREADY ordered from least to most complex (translation -> rigid ->
    similarity -> affine).

    Selects the simplest model whose validation RMSE is not worse than
    best_rmse * complexity_tolerance (that is: if a more complex model
    does not clearly improve, we do not choose it, even if it technically
    has a lower error) — or, if `absolute_good_enough_m` is given, the
    first model that is already below that absolute threshold.
    """
    best_rmse = min(m.rmse_m for _, m in models_and_metrics)
    for model, metrics in models_and_metrics:
        if absolute_good_enough_m is not None and metrics.rmse_m <= absolute_good_enough_m:
            return model, metrics, "absolute threshold reached"
        if metrics.rmse_m <= best_rmse * complexity_tolerance:
            return model, metrics, "simplest model within tolerance of the best RMSE"
    # Fallback: the best by RMSE, if none met the tolerance criterion
    # (it should not happen except with very little data).
    best = min(models_and_metrics, key=lambda mm: mm[1].rmse_m)
    return best[0], best[1], "fallback: best RMSE (no model met the tolerance)"