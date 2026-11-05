"""Smoke tests (import/compile everything) and an end-to-end test on synthetic data.

The end-to-end test is marked `slow` (≈25 s, ~1 GB of RAM) and is NOT run by default:
`pytest -m slow -o addopts=""`.
"""
import importlib
import py_compile
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_MODULES = ["apply_fusion", "band_fusion", "blob_matching", "coarse_registration",
                   "cpd_registration", "crs_validation", "feature_matching", "grid_utils", "icp2d",
                   "las_representations", "model_fitting", "pipeline", "qc_report",
                   "regional_consistency", "shape_filters", "tif_representations", "visualization"]


@pytest.mark.parametrize("name", PACKAGE_MODULES)
def test_package_modules_import(name):
    importlib.import_module(f"tif_las_registration.{name}")


def test_all_python_files_compile():
    files = [*ROOT.glob("tif_las_registration/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("tests/*.py")]
    assert len(files) > 25
    for f in files:
        py_compile.compile(str(f), doraise=True)


def test_visualization_has_no_shadowed_duplicates():
    """Regression: visualization.py had 3 functions defined twice (the 2nd shadowed the 1st)."""
    import ast
    tree = ast.parse((ROOT / "tif_las_registration" / "visualization.py").read_text(encoding="utf-8"))
    names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert len(names) == len(set(names)), [n for n in set(names) if names.count(n) > 1]


def test_pipeline_cli_help_runs():
    out = subprocess.run([sys.executable, "-m", "tif_las_registration.pipeline", "--help"],
                         cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "--tif" in out.stdout and "--ms-nir" in out.stdout


@pytest.mark.slow
def test_pipeline_end_to_end_on_synthetic_data(tmp_path):
    """Generates the synthetic data (full size) and runs the pipeline with --force.

    Checks that the WHOLE chain runs and that the output LAS is coherent (same points,
    untouched Z, NDVI assigned). It does NOT require quality control to approve the
    registration with the default parameters (the synthetic TIF yields few keypoints).
    """
    laspy = pytest.importorskip("laspy")
    subprocess.run([sys.executable, str(ROOT / "tests" / "make_synthetic_data.py"), "--out-dir", str(tmp_path)],
                   check=True, timeout=600)
    out = tmp_path / "fusion.las"
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "tif_las_registration.pipeline",
                        "--tif", str(tmp_path / "synthetic_ndvi.tif"), "--las", str(tmp_path / "synthetic_cloud.las"),
                        "--out", str(out), "--coarse-search-margin", "10", "--force"],
                       cwd=ROOT, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    src, res = laspy.read(tmp_path / "synthetic_cloud.las"), laspy.read(out)
    assert len(src.points) == len(res.points)
    np.testing.assert_allclose(np.asarray(res.z), np.asarray(src.z), atol=2e-3)
    valid = np.asarray(res["ndvi_qa_flag"]) == 0
    assert valid.mean() > 0.95
    assert -1.0 <= np.asarray(res["raster_value"])[valid].min() and np.asarray(res["raster_value"])[valid].max() <= 1.0
