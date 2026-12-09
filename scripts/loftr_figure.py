#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Figure 8 (Discussion): LoFTR matches between the post-burn NDVI orthomosaic and
the post-burn point cloud (greenness G/(R+G+B) rasterised on the orthomosaic grid).

Uses the FINAL inputs of the post-burn campaign (the same raster and RAW LAS that
the final registration run used). Nothing is registered or modified here.

Requirements: numpy, rasterio, laspy, matplotlib, torch, kornia
  pip install kornia      (the LoFTR weights are downloaded the first time)

Example (cmd):
  python loftr_figure.py --tif "PATH\\ndvi_post.tif" --las "PATH\\post.las" ^
      --out "D:\\resultados\\loftr_final"
"""
import argparse
import os
import numpy as np
import rasterio
from rasterio.enums import Resampling
import laspy


def read_ndvi(tif, side):
    with rasterio.open(tif) as ds:
        b = ds.bounds
        w_m, h_m = b.right - b.left, b.top - b.bottom
        cell = max(w_m, h_m) / side                      # metres per working cell
        nx, ny = int(round(w_m / cell)), int(round(h_m / cell))
        nx, ny = (nx // 8) * 8, (ny // 8) * 8            # LoFTR needs multiples of 8
        arr = ds.read(1, out_shape=(ny, nx), resampling=Resampling.average,
                      masked=True).astype("float32")
        nodata_mask = np.ma.getmaskarray(arr)
        arr = np.ma.filled(arr, np.nan)
        # same cell size in x and y after cropping to multiples of 8
        cell_x, cell_y = w_m / nx, h_m / ny
        return arr, nodata_mask, b, cell_x, cell_y


def read_greenness(las_path, b, cell_x, cell_y, nx, ny, chunk=5_000_000):
    s = np.zeros((ny, nx), dtype="float64")
    n = np.zeros((ny, nx), dtype="float64")
    with laspy.open(las_path) as f:
        for pts in f.chunk_iterator(chunk):
            x = np.asarray(pts.x)
            y = np.asarray(pts.y)
            r = np.asarray(pts.red, dtype="float64")
            g = np.asarray(pts.green, dtype="float64")
            bl = np.asarray(pts.blue, dtype="float64")
            tot = r + g + bl
            ok = tot > 0
            col = np.floor((x - b.left) / cell_x).astype(int)
            row = np.floor((b.top - y) / cell_y).astype(int)
            ok &= (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
            idx = row[ok] * nx + col[ok]
            s += np.bincount(idx, weights=(g[ok] / tot[ok]), minlength=nx * ny).reshape(ny, nx)
            n += np.bincount(idx, minlength=nx * ny).reshape(ny, nx)
    with np.errstate(invalid="ignore", divide="ignore"):
        gr = np.where(n > 0, s / n, np.nan)
    return gr.astype("float32"), n > 0


def norm01(a, mask_valid):
    v = a[mask_valid & np.isfinite(a)]
    lo, hi = np.percentile(v, [2, 98])
    out = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    out[~(mask_valid & np.isfinite(a))] = 0.0
    return out.astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif", required=True, help="post-burn NDVI GeoTIFF (final input)")
    ap.add_argument("--las", required=True, help="post-burn RAW LAS (final input)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--side", type=int, default=1200, help="working size of the longest side in cells")
    ap.add_argument("--conf", type=float, default=0.3, help="LoFTR confidence threshold")
    ap.add_argument("--pretrained", default="outdoor", choices=["outdoor", "indoor", "indoor_new"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--coh-tol", type=float, default=1.0, help="metres around the median displacement to call a match coherent")
    ap.add_argument("--cell", type=float, default=30.0, help="cell size (m) for the spatial coverage count")
    ap.add_argument("--label", default="Post-burn", help="campaign shown in the figure (Pre-burn, Post-burn, Recovery)")
    ap.add_argument("--letters", action="store_true", help="add (a), (b) to the panel titles")
    ap.add_argument("--scale-m", type=float, default=20.0, help="length of the scale bar (m)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import torch
    import kornia.feature as KF
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})

    ndvi, ndvi_nodata, b, cx, cy = read_ndvi(a.tif, a.side)
    ny, nx = ndvi.shape
    print(f"working grid: {nx} x {ny} cells, {cx:.3f} x {cy:.3f} m/cell", flush=True)
    gr, has_pts = read_greenness(a.las, b, cx, cy, nx, ny)

    img0 = norm01(ndvi, ~ndvi_nodata)          # orthomosaic NDVI
    img1 = norm01(gr, has_pts)                  # LAS greenness

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    matcher = KF.LoFTR(pretrained=a.pretrained).to(dev).eval()
    t0 = torch.from_numpy(img0)[None, None].to(dev)
    t1 = torch.from_numpy(img1)[None, None].to(dev)
    with torch.no_grad():
        out = matcher({"image0": t0, "image1": t1})
    k0 = out["keypoints0"].cpu().numpy()
    k1 = out["keypoints1"].cpu().numpy()
    cf = out["confidence"].cpu().numpy()
    keep = cf >= a.conf
    k0, k1, cf = k0[keep], k1[keep], cf[keep]
    n = len(cf)
    print(f"LoFTR matches with confidence >= {a.conf}: {n}", flush=True)

    # displacement of every match in metres (same grid, so a coherent registration
    # would show a nearly constant displacement vector)
    d = (k1 - k0) * np.array([cx, cy])
    d[:, 1] *= -1.0
    coh = np.zeros(n, dtype=bool)
    if n:
        med = np.median(d, axis=0)
        dev_m = np.hypot(*(d - med).T)
        coh = dev_m <= a.coh_tol
        print(f"median displacement (dx, dy): ({med[0]:.2f}, {med[1]:.2f}) m", flush=True)
        print(f"deviation from the median displacement: median {np.median(dev_m):.2f} m, "
              f"P95 {np.percentile(dev_m, 95):.2f} m, max {dev_m.max():.2f} m", flush=True)
        for tol in (0.3, 0.5, 0.7, 1.0, 2.0):
            m = int((dev_m <= tol).sum())
            print(f"  within {tol:.1f} m of the median: {m} of {n} ({100.0 * m / n:.1f}%)", flush=True)
        # spatial coverage of the coherent matches, in map metres from the raster origin
        xy = k0[coh] * np.array([cx, cy])
        cells = {(int(x // a.cell), int(y // a.cell)) for x, y in xy}
        print(f"coherent matches (<= {a.coh_tol:.1f} m): {int(coh.sum())}, occupying {len(cells)} cells of {a.cell:.0f} m", flush=True)
        # robust translation from the coherent subset
        if coh.sum():
            m2 = np.median(d[coh], axis=0)
            print(f"median displacement of the coherent subset: ({m2[0]:.2f}, {m2[1]:.2f}) m", flush=True)

    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    ax[0].imshow(np.ma.masked_invalid(ndvi), cmap="RdYlGn", vmin=-0.1, vmax=0.9)
    ax[0].scatter(k0[~coh, 0], k0[~coh, 1], marker="x", s=14, c="black", linewidths=0.6, label="inconsistent with the median shift")
    sc0 = ax[0].scatter(k0[coh, 0], k0[coh, 1], c=cf[coh], s=16, cmap="viridis", vmin=a.conf, vmax=1.0,
                        edgecolors="white", linewidths=0.3, label=f"within {a.coh_tol:.1f} m of the median shift")
    ax[0].legend(loc="lower left", fontsize=8, framealpha=0.8)
    ax[0].set_title(("(a) " if a.letters else "") + f"{a.label}: NDVI orthomosaic, {n} LoFTR matches, {int(coh.sum())} coherent (colour = confidence)")
    ax[1].imshow(np.power(img1, 0.5), cmap="gray", vmin=0, vmax=1)  # gamma only for display
    ax[1].scatter(k1[~coh, 0], k1[~coh, 1], marker="x", s=14, c="red", linewidths=0.6,
                  label="inconsistent with the median shift")
    ax[1].scatter(k1[coh, 0], k1[coh, 1], c=cf[coh], s=16, cmap="viridis", vmin=a.conf, vmax=1.0,
                  edgecolors="white", linewidths=0.3, label=f"within {a.coh_tol:.1f} m of the median shift")
    ax[1].legend(loc="lower left", fontsize=8, framealpha=0.8)
    ax[1].set_title(("(b) " if a.letters else "") + f"{a.label}: point cloud (reconstructed greenness)")
    # show the area covered by the point cloud in both panels
    rr, cc = np.where(has_pts)
    pad = 10
    for x in ax:
        x.set_xlim(max(cc.min() - pad, 0), min(cc.max() + pad, nx))
        x.set_ylim(min(rr.max() + pad, ny), max(rr.min() - pad, 0))
        x.axis("off")
        # scale bar (the working grid has cx metres per cell)
        x0, x1 = x.get_xlim()
        yb, yt = x.get_ylim()
        L = a.scale_m / cx
        bx, by = x1 - 0.04 * (x1 - x0) - L, yb - 0.05 * (yb - yt)
        x.plot([bx, bx + L], [by, by], color="white", lw=6, solid_capstyle="butt", zorder=8)
        x.plot([bx, bx + L], [by, by], color="black", lw=3, solid_capstyle="butt", zorder=9)
        x.text(bx + L / 2, by - 0.02 * (yb - yt), f"{a.scale_m:g} m", ha="center", va="bottom", fontsize=10,
               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=10)
    cb = fig.colorbar(sc0, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("LoFTR confidence")
    tag = a.label.lower().replace("-", "").replace(" ", "")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"fig_loftr_{tag}.{ext}"), dpi=300, bbox_inches="tight")
    print("figure:", os.path.join(a.out, f"fig_loftr_{tag}.png"), flush=True)


if __name__ == "__main__":
    main()