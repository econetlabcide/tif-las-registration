"""LAS and GeoTIFF input/output tests: apply_fusion (transform + sample NDVI + write LAS)
and band_fusion (add multispectral bands as extra dimensions)."""
from types import SimpleNamespace

import laspy
import numpy as np
import pyproj
import pytest
import rasterio
from rasterio.transform import Affine

from tif_las_registration import apply_fusion, band_fusion, model_fitting as mf

X0, Y0, GSD, W, H = 685000.0, 4372100.0, 1.0, 100, 100


def _write_ramp_tif(path, value_of_col, nodata=-9999.0):
    """100x100 GeoTIFF at 1 m/px whose value depends only on the column: v = value_of_col(column centre)."""
    cols = np.arange(W) + 0.5
    arr = np.tile(value_of_col(cols).astype("float32"), (H, 1))
    with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=1, dtype="float32",
                       crs="EPSG:32630", transform=Affine(GSD, 0, X0, 0, -GSD, Y0), nodata=nodata) as d:
        d.write(arr, 1)


def _write_las(path, x, y, z):
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.scales = [1e-3, 1e-3, 1e-3]
    header.offsets = [X0, Y0 - H, 0.0]
    header.add_crs(pyproj.CRS.from_epsg(32630))
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z
    las.write(path)


@pytest.fixture()
def scene(tmp_path):
    rng = np.random.default_rng(3)
    n = 2000
    x = X0 + rng.uniform(20, 80, n)
    y = Y0 - H + rng.uniform(20, 80, n)
    z = rng.uniform(900, 930, n)
    tif, las = tmp_path / "ndvi.tif", tmp_path / "in.las"
    _write_ramp_tif(tif, lambda c: c / 200.0)          # NDVI = (x - X0)/200  en [0, 0.5]
    _write_las(las, x, y, z)
    return SimpleNamespace(tif=str(tif), las=str(las), x=x, y=y, z=z, tmp=tmp_path)


def _qc():
    return SimpleNamespace(rmse_val_m=0.05, p95_val_m=0.08, rmse_val_px=0.6, n_inliers=50, reliable=True)


def _translation(dx, dy):
    return mf.FittedModel("traslacion", 2, np.array([[1, 0, dx], [0, 1, dy]], float),
                          dx, dy, 0.0, 1.0, 10, 10)


def test_apply_fusion_bakes_xy_keeps_z_and_samples_ndvi(scene):
    out = str(scene.tmp / "out.las")
    model = _translation(3.0, -2.0)
    stats = apply_fusion.apply_transform_and_fuse(scene.las, scene.tif, out, model, _qc())
    assert stats["n_total"] == len(scene.x) and stats["n_ok"] == len(scene.x)
    res = laspy.read(out)
    # Option A: corrected X,Y; Z untouched (to the 1 mm scale resolution)
    np.testing.assert_allclose(np.asarray(res.x), scene.x + 3.0, atol=2e-3)
    np.testing.assert_allclose(np.asarray(res.y), scene.y - 2.0, atol=2e-3)
    np.testing.assert_allclose(np.asarray(res.z), scene.z, atol=2e-3)
    # NDVI sampled at the ALREADY corrected position (linear ramp => exact bilinear)
    np.testing.assert_allclose(np.asarray(res["raster_value"]), (scene.x + 3.0 - X0) / 200.0, atol=1e-4)
    assert (np.asarray(res["ndvi_qa_flag"]) == 0).all()
    vlr = [v for v in res.header.vlrs if v.user_id == "FUSION_RASTER"]
    assert len(vlr) == 1 and b"traslacion" in vlr[0].record_data


def test_apply_fusion_keep_original_xy_option_b(scene):
    out = str(scene.tmp / "outB.las")
    apply_fusion.apply_transform_and_fuse(scene.las, scene.tif, out, _translation(3.0, -2.0), _qc(),
                                          bake_transform_into_xy=False)
    res = laspy.read(out)
    np.testing.assert_allclose(np.asarray(res.x), scene.x, atol=2e-3)       # X,Y untouched
    np.testing.assert_allclose(np.asarray(res["raster_value"]), (scene.x + 3.0 - X0) / 200.0, atol=1e-4)


def test_apply_fusion_flags_no_coverage_and_anomalous(scene):
    # points shifted outside the raster => qa_flag 1 and sentinel value
    out = str(scene.tmp / "out_far.las")
    stats = apply_fusion.apply_transform_and_fuse(scene.las, scene.tif, out, _translation(500.0, 0.0), _qc())
    assert stats["n_no_coverage"] == len(scene.x)
    res = laspy.read(out)
    assert (np.asarray(res["ndvi_qa_flag"]) == 1).all()
    assert (np.asarray(res["raster_value"]) == -9999.0).all()
    # raster with values outside [-1, 1] => qa_flag 2 (anomalous, not hidden)
    tif2 = scene.tmp / "ndvi_bad.tif"
    _write_ramp_tif(tif2, lambda c: 2.0 + 0 * c)
    out2 = str(scene.tmp / "out_anom.las")
    stats2 = apply_fusion.apply_transform_and_fuse(scene.las, str(tif2), out2, _translation(0, 0), _qc())
    assert stats2["n_anomalous"] == len(scene.x)
    assert (np.asarray(laspy.read(out2)["ndvi_qa_flag"]) == 2).all()


def test_apply_fusion_rejects_bad_interpolation(scene):
    with pytest.raises(ValueError):
        apply_fusion.apply_transform_and_fuse(scene.las, scene.tif, str(scene.tmp / "x.las"),
                                              _translation(0, 0), _qc(), interpolation="cubic")


def test_band_fusion_adds_extra_dimensions(scene):
    fused = str(scene.tmp / "fused.las")
    apply_fusion.apply_transform_and_fuse(scene.las, scene.tif, fused, _translation(0.0, 0.0), _qc())
    red, nir = scene.tmp / "red.tif", scene.tmp / "nir.tif"
    _write_ramp_tif(red, lambda c: 0.10 + 0 * c)
    _write_ramp_tif(nir, lambda c: 0.10 * (1 + c / 200.0) / (1 - c / 200.0))   # => (nir-red)/(nir+red) = c/200
    out = str(scene.tmp / "fused_ms.las")
    stats = band_fusion.add_bands_to_las(fused, {"red": str(red), "nir": str(nir)}, out_path=out,
                                         ref_tif=scene.tif, verbose=False)
    res = laspy.read(out)
    dims = set(res.point_format.dimension_names)
    assert {"ms_red", "ms_nir", "raster_value", "ndvi_qa_flag"} <= dims
    np.testing.assert_allclose(np.asarray(res["ms_red"]), 0.10, atol=1e-6)
    assert stats["ndvi_check_r"] is not None and stats["ndvi_check_r"] > 0.99
    # in place: without out_path it replaces the input file
    band_fusion.add_bands_to_las(fused, {"red": str(red)}, verbose=False)
    assert "ms_red" in laspy.read(fused).point_format.dimension_names


def test_band_fusion_validates_arguments(scene):
    with pytest.raises(ValueError):
        band_fusion.add_bands_to_las(scene.las, {"ultravioleta": scene.tif}, verbose=False)
    with pytest.raises(FileNotFoundError):
        band_fusion.add_bands_to_las(scene.las, {"red": "no_existe.tif"}, verbose=False)


def test_sample_band_nearest_vs_bilinear(scene):
    x = np.array([X0 + 10.25, X0 + 10.75])
    y = np.array([Y0 - 50.5, Y0 - 50.5])
    near = band_fusion.sample_band_at_points(scene.tif, x, y, interpolation="nearest")
    np.testing.assert_allclose(near, [10.5 / 200, 10.5 / 200], atol=1e-6)   # pixel col 10 (centre 10.5)
    bil = band_fusion.sample_band_at_points(scene.tif, x, y, interpolation="bilinear")
    np.testing.assert_allclose(bil, [(10.25) / 200, (10.75) / 200], atol=1e-6)
