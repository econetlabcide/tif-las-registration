"""
Independent cross-validation by 2D ICP on path/ground skeletons
(Stage 4 of the user's request and Stage C/13).

The main fit of the transformation is done by feature matching
(feature_matching.py + model_fitting.py). As an INDEPENDENT check —not as
the main method— a classic 2D ICP is run between the skeleton of the TIF
path mask and the skeleton of the LAS "ground-level" mask (already
corrected by the main model), using only nearest neighbour + iterative
rigid refitting.

If the result of this ICP (residual rotation/translation) is consistent
with the main model (small residual), it is a second source of evidence
that the registration is reliable. If it diverges, it is a warning sign
that is reflected in the quality-control report.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial import cKDTree

from .grid_utils import RegGrid
from .model_fitting import _kabsch_umeyama, _matrix_to_params


@dataclasses.dataclass
class ICPResult:
    converged: bool
    n_iterations: int
    residual_rmse_m: float
    extra_dx_m: float
    extra_dy_m: float
    extra_rotation_deg: float
    n_correspondences: int
    matched_src: np.ndarray = None   # (M,2) LAS points (already corrected by the final ICP model) that did find a match
    matched_tgt: np.ndarray = None   # (M,2) their corresponding match in the TIF


def _skeleton_to_world_points(skeleton: np.ndarray, grid: RegGrid, max_points: int = 20000):
    rows, cols = np.nonzero(skeleton)
    if len(rows) == 0:
        return np.zeros((0, 2))
    if len(rows) > max_points:
        idx = np.random.default_rng(0).choice(len(rows), size=max_points, replace=False)
        rows, cols = rows[idx], cols[idx]
    xs, ys = grid.pixel_to_world(cols.astype(float), rows.astype(float))
    return np.stack([xs, ys], axis=1)


def run_icp(tif_skeleton: np.ndarray, las_skeleton_already_corrected: np.ndarray,
            grid: RegGrid, max_iters: int = 30, tol_m: float = 1e-4,
            max_corr_dist_m: float = 1.0) -> ICPResult:
    tgt = _skeleton_to_world_points(tif_skeleton, grid)
    src = _skeleton_to_world_points(las_skeleton_already_corrected, grid)
    return run_icp_on_points(tgt, src, max_iters, tol_m, max_corr_dist_m)


def run_icp_on_points(tgt: np.ndarray, src: np.ndarray, max_iters: int = 30,
                       tol_m: float = 1e-4, max_corr_dist_m: float = 1.0) -> ICPResult:
    """Same as run_icp but receiving 2D (world) point clouds that have
    already been extracted, instead of skeleton arrays + grid. Useful
    when the starting point `src` has already been transformed by the
    main model (pipeline.py) and does not live on the original grid."""
    if len(tgt) < 20 or len(src) < 20:
        return ICPResult(False, 0, float("nan"), float("nan"), float("nan"),
                          float("nan"), 0)

    tree = cKDTree(tgt)
    cur = src.copy()
    cumulative_M = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
    prev_rmse = np.inf
    converged = False
    n_corr = 0
    matched_src_final = np.zeros((0, 2))
    matched_tgt_final = np.zeros((0, 2))

    for it in range(max_iters):
        dists, idx = tree.query(cur, k=1, distance_upper_bound=max_corr_dist_m)
        valid = np.isfinite(dists)
        n_corr = int(valid.sum())
        if n_corr < 20:
            break
        matched_src = cur[valid]
        matched_tgt = tgt[idx[valid]]
        matched_src_final = matched_src
        matched_tgt_final = matched_tgt

        M_step = _kabsch_umeyama(matched_src, matched_tgt, allow_scale=False)
        ones = np.ones((len(cur), 1))
        cur = (M_step @ np.concatenate([cur, ones], axis=1).T).T

        cum_ones = np.array([[cumulative_M[0, 2]], [cumulative_M[1, 2]], [1.0]])
        new_t = M_step[:, :2] @ cum_ones[:2, 0] + M_step[:, 2]
        new_R = M_step[:, :2] @ cumulative_M[:, :2]
        cumulative_M = np.column_stack([new_R, new_t])

        rmse = float(np.sqrt(np.mean(np.sum((matched_tgt - matched_src) ** 2, axis=1))))
        if abs(prev_rmse - rmse) < tol_m:
            converged = True
            prev_rmse = rmse
            break
        prev_rmse = rmse

    # pivot = centroid of the original source points: same reason as in
    # model_fitting.py — the raw M[:,2] of the composition of rotations
    # about the origin (0,0) is not interpretable with UTM coordinates.
    pivot = src.mean(axis=0)
    dx, dy, rot, _scale = _matrix_to_params(
        np.column_stack([cumulative_M[:, :2], cumulative_M[:, 2]]), pivot)

    return ICPResult(
        converged=converged, n_iterations=it + 1, residual_rmse_m=prev_rmse,
        extra_dx_m=dx, extra_dy_m=dy, extra_rotation_deg=rot, n_correspondences=n_corr,
        matched_src=matched_src_final, matched_tgt=matched_tgt_final)


def icp_sensitivity_analysis(tgt: np.ndarray, src: np.ndarray,
                              distances_to_try_m: list = None) -> list:
    """Specific diagnostic to distinguish "the ICP converges to the
    correct solution" from "the ICP has locked onto a PARALLEL stretch of
    path that is not the real one" (local minimum, see audit).

    The full ICP is re-run with different maximum nearest-neighbour
    matching radii (`max_corr_dist_m`), from most lenient to strictest.
    Interpretation:

    - If `extra_dx_m`/`extra_dy_m`/`residual_rmse_m` remain stable
      (similar) at all radii, even the strictest -> the ICP is genuinely
      finding the same stretch of path in every case: it is a genuine
      correspondence.
    - If the result CHANGES substantially when the radius is narrowed (in
      particular if the number of correspondences collapses and/or
      `extra_dy_m` changes sign or magnitude) -> a sign that at more
      lenient radii the ICP was matching with a neighbouring but
      different stretch of path (false positive due to the typical
      spacing between parallel paths in the plot), not the correct one.
    """
    if distances_to_try_m is None:
        distances_to_try_m = [1.0, 0.5, 0.3, 0.2, 0.15]
    results = []
    for d in distances_to_try_m:
        res = run_icp_on_points(tgt, src, max_corr_dist_m=d)
        results.append((d, res))
    return results
