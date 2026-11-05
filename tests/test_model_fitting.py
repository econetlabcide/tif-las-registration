"""model_fitting tests: recovery of known transformations, robustness to outliers,
gross-outlier rejection, train/val split and model selection."""
import numpy as np
import pytest

from tif_las_registration import model_fitting as mf

RNG = np.random.default_rng(1)
ORIGIN = np.array([685000.0, 4372000.0])   # UTM-like coordinates (large values, on purpose)


def _make_pairs(n=200, theta_deg=0.5, scale=1.0, t=(3.7, -2.3)):
    xy_las = ORIGIN + RNG.uniform(0, 100, size=(n, 2))
    pivot = xy_las.mean(axis=0)
    th = np.radians(theta_deg)
    R = scale * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy_tif = (xy_las - pivot) @ R.T + pivot + np.asarray(t)
    return xy_las, xy_tif


def test_apply_equals_homogeneous_matrix_product():
    xy_las, xy_tif = _make_pairs()
    m = mf.fit_rigid_or_similarity(xy_las, xy_tif, allow_scale=False, ransac_thresh_px_m=0.05)
    homog = np.c_[xy_las, np.ones(len(xy_las))]
    np.testing.assert_allclose(m.apply(xy_las), (m.matrix @ homog.T).T, atol=1e-6)


def test_rigid_recovers_known_transform():
    xy_las, xy_tif = _make_pairs(theta_deg=0.5, t=(3.7, -2.3))
    m = mf.fit_rigid_or_similarity(xy_las, xy_tif, allow_scale=False, ransac_thresh_px_m=0.05)
    assert m.name == "rigido" and m.n_dof == 3
    assert m.rotation_deg == pytest.approx(0.5, abs=1e-6)
    assert (m.dx, m.dy) == pytest.approx((3.7, -2.3), abs=1e-6)
    assert np.abs(m.apply(xy_las) - xy_tif).max() < 1e-6


def test_similarity_recovers_scale():
    xy_las, xy_tif = _make_pairs(theta_deg=-0.3, scale=1.0004, t=(1.0, 2.0))
    m = mf.fit_rigid_or_similarity(xy_las, xy_tif, allow_scale=True, ransac_thresh_px_m=0.05)
    assert m.name == "similitud" and m.n_dof == 4
    assert m.scale == pytest.approx(1.0004, abs=1e-8)
    assert np.abs(m.apply(xy_las) - xy_tif).max() < 1e-5


def test_translation_is_robust_to_outliers():
    xy_las, xy_tif = _make_pairs(theta_deg=0.0, t=(0.8, -0.4))
    xy_tif = xy_tif.copy()
    xy_tif[:15] += RNG.uniform(20, 40, size=(15, 2))        # ~7 % de outliers groseros
    m = mf.fit_translation(xy_las, xy_tif)
    assert (m.dx, m.dy) == pytest.approx((0.8, -0.4), abs=1e-6)


def test_ransac_rigid_is_robust_to_outliers():
    xy_las, xy_tif = _make_pairs(n=300, theta_deg=0.4, t=(2.0, 1.0))
    xy_tif = xy_tif.copy()
    xy_tif[:90] += RNG.uniform(-30, 30, size=(90, 2))       # 30 % de outliers
    m = mf.fit_rigid_or_similarity(xy_las, xy_tif, allow_scale=False, ransac_thresh_px_m=0.1)
    assert m.rotation_deg == pytest.approx(0.4, abs=1e-3)
    assert m.n_train_inliers >= 200


def test_affine_fit_recovers_with_local_coordinates():
    xy_las, xy_tif = _make_pairs(theta_deg=0.2, scale=1.0002, t=(0.5, 0.5))
    c = xy_las.mean(axis=0)                      # local (centred) coordinates: no loss of precision
    m = mf.fit_affine(xy_las - c, xy_tif - c, ransac_thresh_px_m=0.05)
    assert m.name == "afin" and m.n_dof == 6 and m.n_train_inliers == len(xy_las)
    assert np.abs(m.apply(xy_las - c) - (xy_tif - c)).max() < 1e-4


@pytest.mark.xfail(strict=True, reason="FINDING H1: fit_affine converts the coordinates to float32; with "
                   "UTM (northing ~4.4e6) the resolution is 0.5 m and the fit loses precision. "
                   "See README, section 13. If it is fixed (centre before converting), this test "
                   "will pass and the xfail must be removed.")
def test_affine_fit_with_raw_utm_coordinates_is_exact():
    xy_las, xy_tif = _make_pairs(theta_deg=0.2, scale=1.0002, t=(0.5, 0.5))
    m = mf.fit_affine(xy_las, xy_tif, ransac_thresh_px_m=0.05)
    assert np.abs(m.apply(xy_las) - xy_tif).max() < 1e-2


def test_evaluate_metrics_on_perfect_fit_are_zero():
    xy_las, xy_tif = _make_pairs()
    m = mf.fit_rigid_or_similarity(xy_las, xy_tif, allow_scale=False, ransac_thresh_px_m=0.05)
    met = mf.evaluate(m, xy_las, xy_tif)
    assert met.rmse_m < 1e-6 and met.p95_m < 1e-6 and met.n_val == len(xy_las)
    assert met.rmse_px(0.08) == pytest.approx(met.rmse_m / 0.08)


def test_reject_gross_outliers_removes_only_bad_points():
    xy_las, xy_tif = _make_pairs(n=100, theta_deg=0.0, t=(1.0, 1.0))
    xy_tif = xy_tif + RNG.normal(0, 0.02, size=xy_tif.shape)
    bad = np.arange(10)
    xy_tif[bad] += 50.0
    r = mf.reject_gross_outliers(xy_las, xy_tif)
    assert r.n_total == 100 and r.n_rejected == 10
    assert not r.keep_mask[bad].any() and r.keep_mask[10:].all()


def test_reject_gross_outliers_absolute_cap():
    xy_las, xy_tif = _make_pairs(n=100, theta_deg=0.0, t=(0.0, 0.0))
    xy_tif = xy_tif + RNG.normal(0, 0.3, size=xy_tif.shape)   # pool ruidoso
    free = mf.reject_gross_outliers(xy_las, xy_tif)
    capped = mf.reject_gross_outliers(xy_las, xy_tif, max_abs_threshold_m=0.3)
    assert capped.threshold_used_m <= 0.3 + 1e-12
    assert capped.n_rejected >= free.n_rejected


def test_train_val_split_is_disjoint_and_stratified():
    n_per_tile, n_tiles = 20, 5
    tile_ids = np.repeat(np.arange(n_tiles), n_per_tile)
    xy = RNG.uniform(size=(len(tile_ids), 2))
    train, val = mf.train_val_split(xy, xy, tile_ids, val_fraction=0.3, seed=0)
    assert not (train & val).any() and (train | val).all()
    for t in range(n_tiles):                       # each tile contributes to train AND to val
        assert (val & (tile_ids == t)).sum() == 6
        assert (train & (tile_ids == t)).sum() == 14


def _fake(name, rmse):
    model = mf.FittedModel(name, 0, np.eye(2, 3), 0, 0, 0, 1, 0, 0)
    met = mf.ValidationMetrics(rmse, rmse, rmse, rmse, rmse, rmse, rmse, 10)
    return model, met


def test_select_best_model_prefers_simplest_within_tolerance():
    mm = [_fake("traslacion", 0.105), _fake("rigido", 0.100), _fake("similitud", 0.099)]
    model, _, _ = mf.select_best_model(mm, complexity_tolerance=1.10)
    assert model.name == "traslacion"               # 0.105 <= 0.099*1.10
    model, _, _ = mf.select_best_model(mm, complexity_tolerance=1.02)
    assert model.name == "rigido"                   # 0.100 <= 0.099*1.02, translation does not make it


def test_select_best_model_absolute_threshold():
    mm = [_fake("traslacion", 0.20), _fake("rigido", 0.05)]
    model, _, why = mf.select_best_model(mm, complexity_tolerance=1.0, absolute_good_enough_m=0.25)
    assert model.name == "traslacion" and "absolute threshold" in why
