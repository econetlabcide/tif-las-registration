"""Generates synthetic data (NDVI TIF + LAS cloud) with a known transformation
(ground truth) to test the pipeline end to end.

Outputs (by default in this same folder, tests/):
    synthetic_ndvi.tif, synthetic_cloud.las, ground_truth.npy

Usage:
    python tests/make_synthetic_data.py                          # full size (~30 M candidates)
    python tests/make_synthetic_data.py --n-candidates 3000000   # light version for quick tests

Note: with fewer than ~30 M candidates the point density is too low for the pipeline's fine
stage (it finds too few keypoints); use the full size for pipeline runs.
"""
import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
import laspy

_ap = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent),
                 help="Output folder (default: the folder of this script).")
_ap.add_argument("--n-candidates", type=int, default=30_000_000,
                 help="Number of candidate points before density sampling (default 30 M).")
_args = _ap.parse_args()
OUT_DIR = Path(_args.out_dir).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

# --- Parameters mimicking the user's real data (at a reduced scale
# so that the test runs quickly, but with an equivalent GSD and structure) ---
GSD = 0.05          # 5 cm/px (instead of 1.76 cm, to speed up the test)
WIDTH_M = 120.0
HEIGHT_M = 100.0
W_PX = int(WIDTH_M / GSD)
H_PX = int(HEIGHT_M / GSD)
ORIGIN_X = 685600.0
ORIGIN_Y = 4372600.0

TRUE_DX = 3.7       # true TIF->LAS shift that the pipeline must recover
TRUE_DY = -2.3
TRUE_ROT_DEG = 0.6
TRUE_SCALE = 1.0004

print(f"Ground truth to recover: dx={TRUE_DX}, dy={TRUE_DY}, "
      f"rot={TRUE_ROT_DEG} deg, scale={TRUE_SCALE}")

# --- Generate synthetic NDVI: vegetation background (highly correlated noise),
# with 2 curved low-NDVI paths ---
yy, xx = np.mgrid[0:H_PX, 0:W_PX]

# Vegetation: low-frequency noise + fine texture, NDVI ~0.5-0.9
from scipy.ndimage import gaussian_filter
veg_base = 0.7 + 0.15 * gaussian_filter(rng.normal(size=(H_PX, W_PX)), sigma=8)
veg_texture = 0.08 * gaussian_filter(rng.normal(size=(H_PX, W_PX)), sigma=1.5)
ndvi = veg_base + veg_texture

# Paths: two wide curves ~1.2 m
path_mask = np.zeros((H_PX, W_PX), dtype=bool)


def draw_path(t_vals, cx_func, cy_func, width_px_func):
    global path_mask
    cx = cx_func(t_vals)
    cy = cy_func(t_vals)
    w = width_px_func(t_vals)
    for x, y, wp in zip(cx, cy, w):
        r0, r1 = int(y - wp), int(y + wp)
        c0, c1 = int(x - wp), int(x + wp)
        r0, r1 = max(0, r0), min(H_PX, r1)
        c0, c1 = max(0, c0), min(W_PX, c1)
        if r1 <= r0 or c1 <= c0:
            continue
        yy_local, xx_local = np.mgrid[r0:r1, c0:c1]
        dist = np.sqrt((xx_local - x) ** 2 + (yy_local - y) ** 2)
        path_mask[r0:r1, c0:c1] |= dist <= wp


# Network of paths with several bends, junctions and short branches: gives much more
# corner/bifurcation texture so that ORB/AKAZE have something real to
# anchor on (a single perfectly smooth stroke, as in the first version of
# this generator, hardly produces any keypoints).
t = np.linspace(0, 1, 2000)
draw_path(t, lambda t: 50 + 1900 * t, lambda t: 300 + 500 * np.sin(t * 3.3),
           lambda t: 10 + 3 * np.sin(t * 37))
draw_path(t, lambda t: 300 + 500 * np.sin(t * 2.0), lambda t: 20 + 1900 * t,
           lambda t: 9 + 2.5 * np.cos(t * 29))
draw_path(t, lambda t: 200 + 1500 * t, lambda t: 1400 + 350 * np.cos(t * 4.1),
           lambda t: 8 + 2 * np.sin(t * 21))

rng_branch = np.random.default_rng(7)
tb = np.linspace(0, 1, 250)
for k in range(6):
    x0 = rng_branch.uniform(200, W_PX - 200)
    y0 = rng_branch.uniform(200, H_PX - 200)
    ang = rng_branch.uniform(0, 2 * np.pi)
    length = rng_branch.uniform(120, 320)
    draw_path(tb,
               lambda t, x0=x0, ang=ang, length=length: x0 + length * t * np.cos(ang),
               lambda t, y0=y0, ang=ang, length=length: y0 + length * t * np.sin(ang),
               lambda t: 6 + 2 * np.sin(t * 15 + k))

ndvi[path_mask] = 0.08 + 0.05 * rng.normal(size=path_mask.sum())
ndvi = np.clip(ndvi, -0.2, 0.98).astype(np.float32)

# Nodata in one corner (simulates a flight crop)
nodata_mask = (xx < 30) & (yy < 30)
ndvi_out = ndvi.copy()
ndvi_out[nodata_mask] = -10000.0

tif_transform = Affine(GSD, 0, ORIGIN_X, 0, -GSD, ORIGIN_Y + HEIGHT_M)

tif_path = str(OUT_DIR / "synthetic_ndvi.tif")
with rasterio.open(
    tif_path, "w", driver="GTiff", height=H_PX, width=W_PX, count=1, dtype="float32",
    crs="EPSG:32630", transform=tif_transform, nodata=-10000.0,
) as dst:
    dst.write(ndvi_out, 1)
print(f"Synthetic TIF written: {tif_path} ({W_PX}x{H_PX} px, GSD={GSD})")

# --- Generate synthetic LAS point cloud ---
# IMPORTANT (after the rethink to purely XY registration): unlike the first
# version of this generator, the signal that must allow "path" to be told apart
# from "vegetation" in the cloud is now the point DENSITY, not the Z height.
# We simulate a typical photogrammetric reconstruction in which the
# foliage (a lot of repeated texture, movement between passes) reconstructs
# with a LOWER point density per m² than bare ground/paths (stable,
# well-resolved texture) — the specific direction does not matter for testing the
# pipeline, because it tries both polarities and chooses empirically.
n_candidates = _args.n_candidates
cand_x = rng.uniform(0, W_PX, n_candidates)
cand_y = rng.uniform(0, H_PX, n_candidates)
cx_i = np.clip(cand_x.astype(int), 0, W_PX - 1)
cy_i = np.clip(cand_y.astype(int), 0, H_PX - 1)
cand_is_path = path_mask[cy_i, cx_i]

keep_prob = np.where(cand_is_path, 0.85, 0.28)  # paths ~3x denser than vegetation
keep = rng.uniform(size=n_candidates) < keep_prob
px = cand_x[keep]
py = cand_y[keep]
px_i = cx_i[keep]
py_i = cy_i[keep]
is_path = path_mask[py_i, px_i]
n_points = len(px)
print(f"Points after differential-density sampling: {n_points:,} "
      f"(path={is_path.sum():,}, vegetation={(~is_path).sum():,})")

base_z = 900.0 + 0.02 * (px / W_PX) * WIDTH_M  # slight slope
canopy_bump = gaussian_filter(rng.normal(size=(H_PX, W_PX)), sigma=3)
canopy_bump = 1.5 + 1.0 * np.abs(canopy_bump)
z = base_z.copy()
canopy_at_pt = canopy_bump[py_i, px_i]
z = z + np.where(is_path, 0.0, canopy_at_pt) + rng.normal(0, 0.02, n_points)

# Colour: green vegetation, greyish/light paths
red = np.where(is_path, rng.integers(140, 180, n_points), rng.integers(40, 90, n_points))
green = np.where(is_path, rng.integers(135, 175, n_points), rng.integers(90, 150, n_points))
blue = np.where(is_path, rng.integers(120, 160, n_points), rng.integers(30, 70, n_points))

# World coordinates of the TIF (where they would be if the registration were perfect):
x_tifspace = ORIGIN_X + px * GSD
y_tifspace = ORIGIN_Y + HEIGHT_M - py * GSD

# Apply the known INVERSE transformation (rigid + scale) to simulate that
# the LAS is shifted/rotated/scaled with respect to the TIF, as the
# user observes in CloudCompare. TIF = T(LAS) => LAS = T^-1(TIF).
#
# IMPORTANT: the rotation/scale is applied around the local CENTROID of
# the scene, not around the origin of the UTM coordinates (which is ~685000,
# 4372000 m away from here). Rotating raw UTM coordinates directly around
# (0,0) introduces a gigantic apparent translation (thousands of metres) that has
# nothing to do with the real shift to be simulated — it is
# exactly the same reason why model_fitting.py centres the points
# before applying Kabsch/Umeyama.
center = np.array([ORIGIN_X + WIDTH_M / 2, ORIGIN_Y + HEIGHT_M / 2])
theta = np.radians(TRUE_ROT_DEG)
R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
S = TRUE_SCALE
t = np.array([TRUE_DX, TRUE_DY])

xy_tif = np.stack([x_tifspace, y_tifspace], axis=1)
# TIF = center + S*R @ (LAS - center) + t  =>  LAS = center + R^-1 @ (TIF - t - center) / S
R_inv = R.T
xy_las = center + (R_inv @ (xy_tif - t - center).T).T / S

x_las = xy_las[:, 0] + rng.normal(0, 0.01, n_points)  # measurement noise
y_las = xy_las[:, 1] + rng.normal(0, 0.01, n_points)

header = laspy.LasHeader(point_format=2, version="1.2")
header.scales = [1e-6, 1e-6, 1e-6]
header.offsets = [685000.0, 4372000.0, 0.0]
import pyproj
header.add_crs(pyproj.CRS.from_epsg(32630))

las = laspy.LasData(header)
las.x = x_las
las.y = y_las
las.z = z
las.red = red.astype(np.uint16) * 256
las.green = green.astype(np.uint16) * 256
las.blue = blue.astype(np.uint16) * 256
las.classification = np.zeros(n_points, dtype=np.uint8)

las_path = str(OUT_DIR / "synthetic_cloud.las")
las.write(las_path)
print(f"Synthetic LAS written: {las_path} ({n_points:,} points)")

np.save(OUT_DIR / "ground_truth.npy",
        np.array([TRUE_DX, TRUE_DY, TRUE_ROT_DEG, TRUE_SCALE]))
print("Ground truth saved to ground_truth.npy")
