"""
blob_diagnostic.py

STANDALONE DIAGNOSTIC — NOT part of the main pipeline yet.

Option D: instead of looking for paths (thin structures) or generic
textures (ORB/LoFTR), it looks for COMPACT PATCHES of surviving vegetation
within the burnt area — islands of high NDVI in the TIF,
and islands of high greenness in the LAS — and matches them by their relative
GEOMETRIC ARRANGEMENT (like identifying constellations), without needing
them to resemble each other in texture.

Everything is in a single script so that no intermediate files are lost along
the way: extract patches -> match -> fit a real model -> print the
objective RMSE -> draw the result. Everything uses ABSOLUTE paths resolved
explicitly at the start, so that it is clear where everything is saved.

Usage:
    python blob_diagnostic.py --tif postquema_ndvi.tif --las postquema.las \
        --out-dir C:\\ruta\\completa\\diagnostico_blobs
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rasterio
from rasterio.warp import reproject, Resampling
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.morphology import opening, closing, disk

from tif_las_registration.grid_utils import make_grid
from tif_las_registration.las_representations import _scatter_stats_chunked
from tif_las_registration import blob_matching
from tif_las_registration import model_fitting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tif", required=True)
    parser.add_argument("--las", required=True)
    parser.add_argument("--out-dir", required=True,
                         help="Use a full ABSOLUTE path, not a relative name.")
    parser.add_argument("--gsd", type=float, default=0.15)
    parser.add_argument("--min-area-m2", type=float, default=1.0,
                         help="Minimum real area (m²) of a patch to count as a candidate.")
    parser.add_argument("--max-area-m2", type=float, default=400.0,
                         help="Maximum real area (m²) — to avoid picking up huge areas of "
                              "unburnt vegetation at the edge of the plot.")
    parser.add_argument("--min-solidity", type=float, default=0.6)
    parser.add_argument("--max-eccentricity", type=float, default=0.9)
    parser.add_argument("--distance-tolerance-m", type=float, default=3.0,
                         help="How much the distance between a pair of TIF patches and "
                              "their candidate in the LAS may differ, in metres, in order to "
                              "propose them as a matching hypothesis.")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Saving everything in: {out_dir}")
    print()

    with open(os.path.join(out_dir, "las_esta_ejecucion_existe.txt"), "w") as f:
        f.write("If you can see this file, out_dir was resolved correctly.\n")

    print("Loading LAS bounds...")
    import laspy
    with laspy.open(args.las) as f:
        header = f.header
        las_bounds = (header.mins[0], header.mins[1], header.maxs[0], header.maxs[1])

    grid = make_grid(las_bounds, gsd=args.gsd, pad=5.0)
    print(f"Grid: {grid.width}x{grid.height} px @ {args.gsd} m/px")
    min_area_px = args.min_area_m2 / (args.gsd ** 2)
    max_area_px = args.max_area_m2 / (args.gsd ** 2)

    print("Reading NDVI from the TIF...")
    with rasterio.open(args.tif) as src:
        nodata = src.nodatavals[0]
        ndvi_grid = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1), destination=ndvi_grid,
            src_transform=src.transform, src_crs=src.crs, src_nodata=nodata,
            dst_transform=grid.transform, dst_crs=src.crs, dst_nodata=np.nan,
            resampling=Resampling.bilinear)
    valid_tif = ~np.isnan(ndvi_grid)

    print("Reconstructing colour from the LAS...")
    density, has_data, mean_rgb = _scatter_stats_chunked(args.las, grid, chunk_size=2_000_000)
    if mean_rgb is None:
        print("ERROR: this LAS has no embedded RGB.")
        return 1
    r, g, b = mean_rgb[..., 0], mean_rgb[..., 1], mean_rgb[..., 2]
    total = r + g + b
    with np.errstate(invalid="ignore", divide="ignore"):
        greenness = np.where(total > 0, g / np.where(total == 0, np.nan, total), np.nan)

    # --- Surviving-vegetation mask: HIGH NDVI (the opposite of what we
    # used for paths). 3-class multi-Otsu, keeping the HIGH class. ---
    print("Extracting surviving-vegetation patches (TIF)...")
    vals_tif = ndvi_grid[valid_tif]
    cortes = threshold_multiotsu(vals_tif, classes=3)
    veg_mask_tif = valid_tif & (ndvi_grid >= cortes[1])
    veg_mask_tif = opening(veg_mask_tif, disk(1))
    veg_mask_tif = closing(veg_mask_tif, disk(2))
    blobs_tif = blob_matching.extract_blobs(
        veg_mask_tif, min_area_px=min_area_px, max_area_px=max_area_px,
        min_solidity=args.min_solidity, max_eccentricity=args.max_eccentricity)
    print(f"  NDVI threshold (high class of 3): {cortes[1]:.4f}")
    print(f"  Candidate patches in the TIF: {len(blobs_tif)}")

    print("Extracting surviving-vegetation patches (LAS)...")
    valid_green = greenness[has_data & ~np.isnan(greenness)]
    thr_green = float(threshold_otsu(valid_green))
    veg_mask_las = has_data & ~np.isnan(greenness) & (greenness >= thr_green)
    veg_mask_las = opening(veg_mask_las, disk(1))
    veg_mask_las = closing(veg_mask_las, disk(2))
    blobs_las = blob_matching.extract_blobs(
        veg_mask_las, min_area_px=min_area_px, max_area_px=max_area_px,
        min_solidity=args.min_solidity, max_eccentricity=args.max_eccentricity)
    print(f"  Greenness threshold: {thr_green:.4f}")
    print(f"  Candidate patches in the LAS: {len(blobs_las)}")
    print()

    if len(blobs_tif) < 2 or len(blobs_las) < 2:
        print("Too few candidate patches in one of the two sources (minimum 2 to "
              "be able to propose even one pair). Try relaxing --min-area-m2/--min-solidity.")
        return 1

    pts_tif_px = np.array([[bl.row, bl.col] for bl in blobs_tif])
    pts_las_px = np.array([[bl.row, bl.col] for bl in blobs_las])
    x_tif, y_tif = grid.pixel_to_world(pts_tif_px[:, 1], pts_tif_px[:, 0])
    x_las, y_las = grid.pixel_to_world(pts_las_px[:, 1], pts_las_px[:, 0])
    xy_tif_world = np.stack([x_tif, y_tif], axis=1)
    xy_las_world = np.stack([x_las, y_las], axis=1)

    print("Matching patches by geometric pattern (without knowing in advance which is which)...")
    result = blob_matching.match_blob_sets(
        xy_tif_world, xy_las_world, distance_tolerance=args.distance_tolerance_m,
        allow_scale=False, min_inliers=3)
    print(f"Inliers found: {result.n_inliers} out of {result.n_blobs_a} (TIF) / "
          f"{result.n_blobs_b} (LAS) candidates")

    if result.n_inliers < 3:
        print()
        print("Too few inliers for a meaningful fit. This route does not have "
              "enough basis on this plot either with the current parameters.")
    else:
        print()
        print("=== FIT AND VALIDATION (same logic as the main pipeline) ===")
        xy_tif_m = result.pts_a_matched
        xy_las_m = result.pts_b_matched
        n = len(xy_tif_m)
        rng = np.random.default_rng(0)
        idx = rng.permutation(n)
        n_val = max(1, int(round(n * 0.3))) if n >= 5 else 0
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        if len(train_idx) < 2:
            print("Too few inliers to split training/validation meaningfully. "
                  "The fit is shown on all the points, WITHOUT independent validation "
                  "(treat it with more caution than the rest of this project's results).")
            xy_tif_train, xy_las_train = xy_tif_m, xy_las_m
            xy_tif_val, xy_las_val = xy_tif_m, xy_las_m
        else:
            xy_tif_train, xy_las_train = xy_tif_m[train_idx], xy_las_m[train_idx]
            xy_tif_val, xy_las_val = xy_tif_m[val_idx], xy_las_m[val_idx]

        m_rigid = model_fitting.fit_rigid_or_similarity(
            xy_las_train, xy_tif_train, allow_scale=False, ransac_thresh_px_m=3.0)
        metrics = model_fitting.evaluate(m_rigid, xy_las_val, xy_tif_val)
        print(f"Rigid model: dx={m_rigid.dx:.4f} m, dy={m_rigid.dy:.4f} m, "
              f"rot={m_rigid.rotation_deg:.4f}°")
        print(f"Validation RMSE: {metrics.rmse_m:.4f} m | P95: {metrics.p95_m:.4f} m "
              f"(over {len(xy_tif_val)} points)")

    # --- Visualisation ---
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    bg_tif = np.where(valid_tif, ndvi_grid, np.nan)
    axes[0].imshow(bg_tif, cmap="RdYlGn", vmin=-0.2, vmax=1.0)
    axes[0].scatter(pts_tif_px[:, 1], pts_tif_px[:, 0], s=40, facecolors="none",
                     edgecolors="cyan", linewidths=1.5, label="Candidates")
    axes[0].set_title(f"TIF — surviving-vegetation patches ({len(blobs_tif)} candidates)")
    axes[0].axis("off")

    rgb_img = np.stack([r, g, b], axis=-1)
    finite = rgb_img[np.isfinite(rgb_img) & (rgb_img > 0)]
    maxval = np.percentile(finite, 99) if finite.size else 1.0
    rgb_img_norm = np.clip(rgb_img / maxval, 0, 1)
    rgb_img_norm[~has_data] = 1.0
    axes[1].imshow(rgb_img_norm)
    axes[1].scatter(pts_las_px[:, 1], pts_las_px[:, 0], s=40, facecolors="none",
                     edgecolors="magenta", linewidths=1.5, label="Candidates")
    axes[1].set_title(f"LAS — surviving-vegetation patches ({len(blobs_las)} candidates)")
    axes[1].axis("off")

    if result.n_inliers >= 3:
        cols_tif_in, rows_tif_in = grid.world_to_pixel(
            result.pts_a_matched[:, 0], result.pts_a_matched[:, 1])
        cols_las_in, rows_las_in = grid.world_to_pixel(
            result.pts_b_matched[:, 0], result.pts_b_matched[:, 1])
        axes[0].scatter(cols_tif_in, rows_tif_in, s=80, c="lime", marker="x",
                         linewidths=2.5, label="Matched inliers")
        axes[1].scatter(cols_las_in, rows_las_in, s=80, c="lime", marker="x",
                         linewidths=2.5, label="Matched inliers")

    axes[0].legend(loc="upper right")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    out_png = os.path.join(out_dir, "blobs_vegetacion.png")
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print()
    print(f"Image saved: {out_png}")


if __name__ == "__main__":
    exit(main() or 0)
