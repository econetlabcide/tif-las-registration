"""Tests of the geometric modules: grid, coarse registration, patch matching,
regional consistency, ICP, shape filters, CPD and QC."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage as ndi

from tif_las_registration import (blob_matching, coarse_registration, cpd_registration, grid_utils,
                                  icp2d, model_fitting as mf, qc_report, regional_consistency,
                                  shape_filters)

RNG = np.random.default_rng(7)


# ------------------------------------------------------------------ grid_utils
def test_make_grid_covers_bounds_with_pad_and_roundtrips():
    g = grid_utils.make_grid((100.0, 200.0, 140.0, 260.0), gsd=0.5, pad=5.0)
    assert g.width == 100 and g.height == 140          # (40+10)/0.5 x (60+10)/0.5
    xs, ys = np.array([100.0, 139.9]), np.array([200.0, 259.9])
    cols, rows = g.world_to_pixel(xs, ys)
    assert (cols >= 0).all() and (cols < g.width).all() and (rows >= 0).all() and (rows < g.height).all()
    x2, y2 = g.pixel_to_world(cols, rows)
    np.testing.assert_allclose(x2, xs, atol=1e-9)
    np.testing.assert_allclose(y2, ys, atol=1e-9)
    assert g.shape == (g.height, g.width)


# --------------------------------------------------------- coarse_registration
def test_phase_correlation_recovers_shift_with_documented_sign():
    gsd = 0.4
    base = ndi.gaussian_filter(RNG.normal(size=(256, 256)), 4).astype(np.float32)
    row_shift, col_shift = 5, 8                         # the "LAS" content has moved by this much
    moved = ndi.shift(base, (row_shift, col_shift), order=1, mode="constant")
    res = coarse_registration.estimate_coarse_translation(base, moved, gsd=gsd)
    # To align `moved` with `base` it must be moved back: -col_shift px in x and +row_shift px in y (world)
    assert res.dx_m == pytest.approx(-col_shift * gsd, abs=0.05)
    assert res.dy_m == pytest.approx(+row_shift * gsd, abs=0.05)
    assert 0.0 <= res.confidence <= 1.0


def test_brute_force_cross_check_agrees_with_phase_correlation():
    gsd = 0.4
    base = ndi.gaussian_filter(RNG.normal(size=(120, 120)), 3).astype(np.float32)
    moved = ndi.shift(base, (-3, 4), order=1, mode="constant")
    res = coarse_registration.brute_force_cross_check(base, moved, gsd=gsd, search_radius_m=3.0, step_m=gsd)
    assert res.dx_m == pytest.approx(-4 * gsd, abs=gsd)
    assert res.dy_m == pytest.approx(-3 * gsd, abs=gsd)


# --------------------------------------------------------------- blob_matching
def test_match_blob_sets_recovers_rigid_transform_with_distractors():
    a = RNG.uniform(0, 100, size=(40, 2))
    th, t = np.radians(1.5), np.array([2.2, -1.4])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    # b = inverse transformation of a subset of a (+ distractors with no partner)
    b_true = (a[:30] - t) @ R           # R^-1 = R^T  =>  (p - t) @ R
    b = np.vstack([b_true + RNG.normal(0, 0.02, b_true.shape), RNG.uniform(0, 100, size=(10, 2))])
    res = blob_matching.match_blob_sets(a, b, distance_tolerance=0.5, allow_scale=False,
                                        min_inliers=5, k_neighbors=8)
    assert res.matrix_2x3 is not None and res.n_inliers >= 25
    pred = res.pts_b_matched @ res.matrix_2x3[:, :2].T + res.matrix_2x3[:, 2]
    assert np.abs(pred - res.pts_a_matched).max() < 0.3


def test_match_blob_sets_too_few_points():
    res = blob_matching.match_blob_sets(np.zeros((1, 2)), np.zeros((5, 2)), distance_tolerance=1.0)
    assert res.n_inliers == 0 and res.matrix_2x3 is None


def test_extract_blobs_filters_by_area_and_shape():
    mask = np.zeros((100, 100), bool)
    yy, xx = np.mgrid[:100, :100]
    mask |= (yy - 30) ** 2 + (xx - 30) ** 2 <= 8 ** 2          # compact disc    -> valid
    mask[60:62, 10:90] = True                                   # barra fina       -> excentricidad alta
    mask[80, 80] = True                                         # 1 pixel          -> minimum area
    blobs = blob_matching.extract_blobs(mask, min_area_px=50, max_area_px=5000)
    assert len(blobs) == 1
    assert blobs[0].row == pytest.approx(30, abs=0.5) and blobs[0].col == pytest.approx(30, abs=0.5)


# ------------------------------------------------------ regional_consistency
def _cells(diffs):
    """4 cells 20 m apart with 10 points each and a constant shift per cell."""
    xy_tif, xy_las = [], []
    for i, d in enumerate(diffs):
        base = np.array([10.0 + 20 * (i % 2), 10.0 + 20 * (i // 2)])
        las = base + RNG.uniform(0, 3, size=(10, 2))
        xy_las.append(las)
        xy_tif.append(las + np.asarray(d))
    return np.vstack(xy_tif), np.vstack(xy_las)


def test_analyze_spatial_consistent_vs_deformed():
    tif, las = _cells([(0.20, -0.10)] * 4)
    ok = regional_consistency.analyze_spatial(tif, las, cell_size_m=15.0, min_points_per_cell=6,
                                              coverage_min_cells=4, consistency_max_std_m=0.05)
    assert ok.coverage_ok and ok.consistency_ok and ok.n_tiles_with_data == 4
    tif, las = _cells([(0.2, 0.0), (0.6, 0.3), (-0.2, 0.1), (0.0, -0.4)])
    bad = regional_consistency.analyze_spatial(tif, las, cell_size_m=15.0, min_points_per_cell=6,
                                               coverage_min_cells=4, consistency_max_std_m=0.05)
    assert bad.coverage_ok and not bad.consistency_ok


def test_analyze_spatial_empty():
    r = regional_consistency.analyze_spatial(np.zeros((0, 2)), np.zeros((0, 2)), cell_size_m=10.0)
    assert not r.coverage_ok and not r.consistency_ok


# ------------------------------------------------------------------------ icp2d
def test_icp_recovers_small_shift_on_jittered_grid():
    gx, gy = np.meshgrid(np.arange(40.0), np.arange(40.0))
    tgt = np.c_[gx.ravel(), gy.ravel()] + RNG.uniform(-0.2, 0.2, size=(1600, 2)) + np.array([500.0, 800.0])
    shift = np.array([0.15, -0.10])                    # < half the spacing: the nearest neighbour is the right one
    res = icp2d.run_icp_on_points(tgt, tgt + shift, max_corr_dist_m=1.0)
    assert res.converged and res.residual_rmse_m < 0.02
    # ICP returns the correction that takes src -> tgt, i.e. -shift
    assert (res.extra_dx_m, res.extra_dy_m) == pytest.approx((-shift[0], -shift[1]), abs=0.02)


def test_icp_on_lines_reduces_error_but_slides_along_the_line():
    """Characterisation: with an L-shaped skeleton (aperture problem), nearest-neighbour ICP reduces
    the residual but cannot identify the shift along each stroke; that is why the pipeline uses
    it only as an independent check, together with a sensitivity analysis."""
    s = np.linspace(0, 40, 600)
    tgt = np.vstack([np.c_[s, np.zeros_like(s)], np.c_[np.zeros_like(s), s]]) + np.array([500.0, 800.0])
    shift = np.array([0.20, -0.15])
    res = icp2d.run_icp_on_points(tgt, tgt + shift, max_corr_dist_m=1.0)
    assert res.converged and res.residual_rmse_m < 0.25 * 0.5     # clear improvement over |shift| = 0.25 m


def test_icp_too_few_points_does_not_converge():
    res = icp2d.run_icp_on_points(np.zeros((5, 2)), np.zeros((5, 2)))
    assert not res.converged


# ---------------------------------------------------------------- shape_filters
def _roadlike_mask():
    mask = np.zeros((120, 120), bool)
    mask[10:13, 5:100] = True                                   # long, thin stroke (track)
    yy, xx = np.mgrid[:120, :120]
    mask |= (yy - 80) ** 2 + (xx - 60) ** 2 <= 10 ** 2           # compact patch
    return mask


def test_loose_filter_keeps_elongated_drops_compact():
    res = shape_filters.filter_roadlike(_roadlike_mask(), shape_filters.ShapeFilterParams(mode="loose"))
    assert not res.fallback_triggered
    assert res.mask[11, 50] and not res.mask[80, 60]


def test_strict_filter_keeps_branched_thin_shapes_and_invalid_mode():
    """'strict' requires EVERYTHING at once: area, length, low solidity and low extent (thin,
    branched shapes — not straight strokes or compact patches)."""
    mask = np.zeros((160, 160), bool)
    idx = np.arange(0, 100)
    for k in range(-1, 2):                                       # thin "X" shape (low solidity and extent)
        mask[np.clip(idx + 10 + k, 0, 159), idx + 10] = True
        mask[np.clip(109 - idx + k, 0, 159), idx + 10] = True
    yy, xx = np.mgrid[:160, :160]
    mask |= (yy - 135) ** 2 + (xx - 135) ** 2 <= 10 ** 2         # compact patch
    p = shape_filters.ShapeFilterParams(mode="strict", min_component_area_px=30, min_length_px=50,
                                        solidity_max=0.5, extent_max=0.15)
    res = shape_filters.filter_roadlike(mask, p)
    assert not res.fallback_triggered
    assert res.mask[60, 60] and not res.mask[135, 135]
    with pytest.raises(ValueError):
        shape_filters.filter_roadlike(mask, shape_filters.ShapeFilterParams(mode="otro"))


def test_filter_fallback_when_nothing_survives():
    mask = np.zeros((60, 60), bool)
    mask[20:40, 20:40] = True                                   # just one compact patch
    res = shape_filters.filter_roadlike(mask, shape_filters.ShapeFilterParams(mode="loose"))
    assert res.fallback_triggered and res.mask.sum() == mask.sum()


# -------------------------------------------------------------------- qc_report
def _qc(rmse_m, p95_m, *, cons_ok=True, cov_ok=True, inliers=100, crs=True, icp=None, mode="required"):
    fitted = SimpleNamespace(name="rigido", rotation_deg=0.1, scale=1.0, n_train_inliers=inliers)
    met = mf.ValidationMetrics(rmse_m, rmse_m, rmse_m, p95_m, p95_m, rmse_m, rmse_m, 50)
    reg = SimpleNamespace(coverage_ok=cov_ok, consistency_ok=cons_ok, n_tiles_with_data=5,
                          std_dx_m=0.01, std_dy_m=0.01)
    return qc_report.build_and_evaluate(crs, 1.0, 1.0, fitted, met, 200, 0.08, reg,
                                        icp_result=icp, icp_crosscheck_mode=mode)


def test_qc_reliable_when_all_criteria_pass():
    r = _qc(0.10, 0.20)                      # 1.25 px y 2.5 px frente a 3 px / 6 px
    assert r.reliable and not r.reasons


@pytest.mark.parametrize("kwargs, fragment", [
    (dict(rmse_m=0.30, p95_m=0.20), "Validation RMSE"),
    (dict(rmse_m=0.10, p95_m=0.60), "Validation P95"),
    (dict(rmse_m=0.10, p95_m=0.20, inliers=10), "Too few inliers"),
    (dict(rmse_m=0.10, p95_m=0.20, cov_ok=False), "Insufficient spatial coverage"),
    (dict(rmse_m=0.10, p95_m=0.20, cons_ok=False), "Inconsistent shift"),
    (dict(rmse_m=0.10, p95_m=0.20, crs=False), "CRS not equivalent"),
])
def test_qc_flags_each_failure(kwargs, fragment):
    r = _qc(**kwargs)
    assert not r.reliable and any(fragment in s for s in r.reasons)


def test_qc_icp_divergence_required_vs_informational():
    icp = SimpleNamespace(converged=True, extra_dx_m=0.8, extra_dy_m=0.6)
    assert not _qc(0.10, 0.20, icp=icp, mode="required").reliable
    assert _qc(0.10, 0.20, icp=icp, mode="informational").reliable


# -------------------------------------------------------------- cpd_registration
@pytest.mark.skipif(not cpd_registration._HAS_PYCPD, reason="pycpd no instalado")
def test_cpd_refinement_reduces_residual_and_applies():
    s = np.linspace(0, 30, 400)
    tgt = np.c_[s, 3 * np.sin(s / 5)] + np.array([100.0, 200.0])
    src = tgt + np.array([0.4, -0.3])
    identity = mf.FittedModel("identidad", 0, np.eye(2, 3), 0, 0, 0, 1, 0, 0)
    out = cpd_registration.fit_cpd_refinement(tgt, src, identity, max_iterations=30)
    assert out is not None
    model, before, after, n_used = out
    assert after < before and n_used == len(src)
    assert model.apply(src[:50]).shape == (50, 2)
    assert cpd_registration.fit_cpd_refinement(tgt[:10], src[:10], identity) is None


# ------------------------------------------------------------- feature_matching
def test_feature_matching_orb_and_requested_detector_both_work():
    from tif_las_registration import feature_matching as fm
    base = ndi.gaussian_filter(RNG.normal(size=(300, 300)), 2.5).astype(np.float32)
    moved = ndi.shift(base, (4, -6), order=1, mode="nearest")
    for det in ("orb", "akaze"):           # 'akaze' falls back to ORB if the OpenCV build lacks it
        kp_a, kp_b, good = fm._detect_and_match(fm._to_uint8(base), fm._to_uint8(moved), det)
        assert len(good) >= 10
        d = np.array([np.subtract(kp_b[m.trainIdx].pt, kp_a[m.queryIdx].pt) for m in good])
        # the median shift between matched keypoints reflects the applied shift (col=-6, row=+4)
        assert np.median(d[:, 0]) == pytest.approx(-6, abs=1.5)
        assert np.median(d[:, 1]) == pytest.approx(4, abs=1.5)
