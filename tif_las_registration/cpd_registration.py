"""
NON-RIGID registration by Coherent Point Drift (CPD) — OPTIONAL method.

IMPORTANT — why this is optional and not just another candidate in the
automatic model selection (translation/rigid/similarity/affine):

CPD, unlike the 4 previous models, has no closed-form formula with few
parameters — it fits a deformation field with as many degrees of freedom
as control points are used. That means it can "memorise" the noise of a
small or poorly distributed set of correspondences instead of capturing
a real deformation of the terrain (overfitting) — exactly the risk that
was identified and already ruled out for TPS. The difference from TPS is
that here we do NOT start from discrete correspondences (ORB points
matched one by one), but from the two COMPLETE point clouds of the path
skeletons (thousands of points, not matched beforehand) — CPD treats
them as probability distributions and looks for the coherent deformation
that best aligns them, with an explicit regularisation (parameter
`alpha`) that penalises abrupt deformations between neighbouring points.

That is why it is ALWAYS run as an additional diagnostic (--try-cpd),
showing how much extra deformation it finds beyond the already chosen
rigid/affine model — but it is NEVER applied to the final LAS unless
explicitly requested with --apply-cpd, precisely so that this decision
is deliberate and informed, not automatic.

Requires: pip install pycpd
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial import cKDTree

try:
    from pycpd import DeformableRegistration
    _HAS_PYCPD = True
except ImportError:
    _HAS_PYCPD = False


@dataclasses.dataclass
class CPDModel:
    """Compatible with the same interface as FittedModel (model_fitting.py):
    exposes .apply(xy), .name, .dx, .dy, .rotation_deg, .scale,
    .n_train_inliers, .n_train_total — so that evaluate()/
    plot_model_comparison() can be reused directly without duplicating
    code, even though internally the transformation is not a 2x3 matrix
    but a non-linear deformation field.
    """
    name: str
    n_dof: int
    dx: float          # mean shift (for reporting only, not the real transformation)
    dy: float
    rotation_deg: float  # NaN: does not apply to a non-rigid deformation
    scale: float          # NaN: does not apply
    n_train_inliers: int
    n_train_total: int
    base_model: object          # FittedModel (rigid/affine) applied BEFORE the CPD refinement
    control_points: np.ndarray  # (M,2) source points (Y) used by CPD, ALREADY pre-aligned by base_model
    W: np.ndarray               # (M,2) fitted deformation coefficients
    beta: float                 # width of the Gaussian kernel
    kernel_truncation_radius: float  # radius beyond which the contribution is ignored (efficiency)

    def apply(self, xy: np.ndarray) -> np.ndarray:
        """First applies the base rigid/affine transformation, and then
        the CPD non-rigid correction, evaluated at the new points by
        Gaussian kernel extension (Eqs. 20-22 of the original paper by
        Myronenko & Song): T(x) = x_base + G(x_base, Y) @ W.

        A cKDTree is used to truncate the sum to the control points that
        are really nearby (the Gaussian kernel decays very quickly beyond
        a few times beta), which is indispensable to be able to apply
        this to clouds of tens/hundreds of millions of points without the
        cost being the full O(N_points x N_control).
        """
        base_xy = self.base_model.apply(xy)
        displacement = _evaluate_deformation_field(
            base_xy, self.control_points, self.W, self.beta, self.kernel_truncation_radius)
        return base_xy + displacement


def _evaluate_deformation_field(query_points: np.ndarray, control_points: np.ndarray,
                                 W: np.ndarray, beta: float, truncation_radius: float,
                                 block: int = 100_000) -> np.ndarray:
    """Evaluates the deformation field at `query_points`, vectorised with
    sparse matrices (scipy.sparse) instead of a point-by-point Python
    loop.

    History of this function (so that there is a record of why the batch
    size is what it is):

    1st version: Python loop over each point (calling query_ball_point
       and doing the product with W individually). With tens of millions
       of points, the overhead of the loop itself —not the computation—
       was the bottleneck: on the order of minutes even for a few
       million points.

    2nd version (this one, corrected after testing it): uses
       `cKDTree.sparse_distance_matrix()` to compute ALL the distances
       below `truncation_radius` at once, and does the product with W as
       a single sparse-matrix by dense-matrix multiplication. It was
       first tried with batches of 2,000,000 points: it worked in an
       isolated test, but when run inside the full pipeline (with the LAS
       and the TIF already loaded in memory) the process died from lack
       of memory — a batch that large, with control points with a fairly
       wide reach, can generate a sparse matrix of tens of millions of
       non-zero entries, several GB for that batch alone. Measured
       empirically: batches of 100,000 points not only avoid that problem
       (much lower memory peak), but are also FASTER than batches of
       2,000,000 (better use of the CPU cache) — which is why that is the
       default value; it is not a speed compromise made for safety, it
       wins on both fronts.
    """
    from scipy.sparse import coo_matrix

    control_tree = cKDTree(control_points)
    n = len(query_points)
    out = np.zeros((n, 2), dtype=np.float64)

    for start in range(0, n, block):
        end = min(start + block, n)
        block_pts = query_points[start:end]
        query_tree = cKDTree(block_pts)

        sdm = query_tree.sparse_distance_matrix(
            control_tree, max_distance=truncation_radius, output_type="coo_matrix")

        if sdm.nnz == 0:
            continue

        weights = np.exp(-(sdm.data ** 2) / (2 * beta ** 2))
        weight_matrix = coo_matrix(
            (weights, (sdm.row, sdm.col)), shape=(len(block_pts), len(control_points))
        ).tocsr()
        out[start:end] = weight_matrix @ W

    return out


def fit_cpd_refinement(tgt_points: np.ndarray, src_points_raw: np.ndarray, base_model,
                        alpha: float = 2.0, beta: float = 2.0, max_iterations: int = 50,
                        max_control_points: int = 3000, seed: int = 0):
    """Fits a non-rigid CPD refinement on the complete skeletons (not
    discrete correspondences), starting from the position already given
    by `base_model` (typically the rigid/affine model chosen by
    model_fitting.select_best_model).

    `tgt_points`: points of the TIF skeleton (world).
    `src_points_raw`: points of the LAS skeleton, in RAW coordinates
    (without any correction) — `base_model` is applied to them in here,
    not beforehand.

    It is subsampled to at most `max_control_points` control points (CPD
    is O(M^2) per iteration in M control points) — if the skeleton has
    more points than that limit, a random sample is taken; this is
    reported in the result.

    Returns None if pycpd is not installed or if there are not enough
    points for a meaningful fit (fewer than 30 in either of the two
    clouds).
    """
    if not _HAS_PYCPD:
        return None
    if len(tgt_points) < 30 or len(src_points_raw) < 30:
        return None

    rng = np.random.default_rng(seed)
    src_aligned = base_model.apply(src_points_raw)

    def _subsample(pts, raw_pts, n_max):
        if len(pts) <= n_max:
            return pts, raw_pts, len(pts)
        idx = rng.choice(len(pts), size=n_max, replace=False)
        return pts[idx], raw_pts[idx], n_max

    tgt_sub = tgt_points if len(tgt_points) <= max_control_points else \
        tgt_points[rng.choice(len(tgt_points), size=max_control_points, replace=False)]
    src_sub, src_raw_sub, n_used = _subsample(src_aligned, src_points_raw, max_control_points)

    reg = DeformableRegistration(X=tgt_sub, Y=src_sub, alpha=alpha, beta=beta,
                                  max_iterations=max_iterations)
    TY, _ = reg.register()

    residual_before = float(np.mean(_nearest_dist(src_sub, tgt_sub))) if len(src_sub) > 0 else float("nan")
    residual_after = float(np.mean(_nearest_dist(TY, tgt_sub))) if len(TY) > 0 else float("nan")

    pivot = src_raw_sub.mean(axis=0)
    displacement_at_pivot = _evaluate_deformation_field(
        base_model.apply(pivot[None, :]), reg.Y, reg.W, reg.beta,
        truncation_radius=4 * reg.beta)[0]

    model = CPDModel(
        name="cpd_no_rigido",
        n_dof=int(reg.Y.shape[0] * 2),
        dx=float(displacement_at_pivot[0]), dy=float(displacement_at_pivot[1]),
        rotation_deg=0.0, scale=1.0,  # do not apply to a non-rigid deformation; they
                                       # are left at 0.0/1.0 (instead of NaN) only so that
                                       # printing/JSON serialisation do not cause problems —
                                       # they must NOT be interpreted as "no real rotation"
        n_train_inliers=n_used, n_train_total=len(src_points_raw),
        base_model=base_model, control_points=reg.Y.copy(), W=reg.W.copy(),
        beta=float(reg.beta), kernel_truncation_radius=4 * float(reg.beta),
    )
    return model, residual_before, residual_after, n_used


def _nearest_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each point of a to the nearest point of b, via cKDTree
    (avoids building the full distance matrix)."""
    tree = cKDTree(b)
    dists, _ = tree.query(a, k=1)
    return dists
