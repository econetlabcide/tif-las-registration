#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Figure 4 (single figure, three campaigns): LoFTR matches on the NDVI orthomosaic of the
pre-burn, post-burn and recovery campaigns, in one row, with the same crop in the three panels.

Same procedure as loftr_figure.py (LoFTR on the NDVI orthomosaic and on the greenness
reconstructed from the RAW point cloud; nothing is registered or modified). The matches of each
campaign are saved in --cache-dir, so the figure can be redrawn without running LoFTR again
(a campaign whose cache file exists is not recomputed; torch and kornia are only needed to compute).

Example (cmd):
  python scripts\\loftr_figure_3panel.py ^
     --pre-tif "...\\1_bu..._ndvi.tif"  --pre-las "...\\PRE1234DEFINITIVO.las" ^
     --post-tif "...\\2_bu..._ndvi.tif" --post-las "...\\POST1234DEFINITIVO.las" ^
     --recov-tif "...\\3_Bu..._ndvi.tif" --recov-las "...\\RECOV1234DEFINITIVO.las" ^
     --cache-dir "...\\results\\loftr\\cache3" --out "...\\results\\loftr"
"""
import argparse
import os
import numpy as np

CAMPS = [("preburn", "Pre-burn"), ("postburn", "Post-burn"), ("recovery", "Recovery")]


def compute(tif, las, a):
    """LoFTR on one campaign (same steps and statistics as loftr_figure.py). Returns a dict."""
    import torch
    import kornia.feature as KF
    from loftr_figure import read_ndvi, read_greenness, norm01
    ndvi, nodata, b, cx, cy = read_ndvi(tif, a.side)
    ny, nx = ndvi.shape
    print(f"working grid: {nx} x {ny} cells, {cx:.3f} x {cy:.3f} m/cell", flush=True)
    gr, has_pts = read_greenness(las, b, cx, cy, nx, ny)
    img0, img1 = norm01(ndvi, ~nodata), norm01(gr, has_pts)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    matcher = KF.LoFTR(pretrained=a.pretrained).to(dev).eval()
    with torch.no_grad():
        out = matcher({"image0": torch.from_numpy(img0)[None, None].to(dev),
                       "image1": torch.from_numpy(img1)[None, None].to(dev)})
    k0, k1, cf = out["keypoints0"].cpu().numpy(), out["keypoints1"].cpu().numpy(), out["confidence"].cpu().numpy()
    keep = cf >= a.conf
    k0, k1, cf = k0[keep], k1[keep], cf[keep]
    n = len(cf)
    d = (k1 - k0) * np.array([cx, cy]); d[:, 1] *= -1.0
    med = np.median(d, axis=0)
    dev_m = np.hypot(*(d - med).T)
    coh = dev_m <= a.coh_tol
    xy = k0[coh] * np.array([cx, cy])
    cells = {(int(x // a.cell), int(y // a.cell)) for x, y in xy}
    print(f"LoFTR matches with confidence >= {a.conf}: {n}")
    print(f"median displacement (dx, dy): ({med[0]:.2f}, {med[1]:.2f}) m")
    print(f"coherent matches (<= {a.coh_tol:.1f} m): {int(coh.sum())}, occupying {len(cells)} cells of {a.cell:.0f} m", flush=True)
    rr, cc = np.where(has_pts)
    return dict(ndvi=ndvi.astype("float32"), left=b.left, top=b.top, cx=cx, cy=cy,
                k0=k0, k1=k1, cf=cf, coh=coh, foot=np.array([rr.min(), rr.max(), cc.min(), cc.max()]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("pre", "post", "recov"):
        ap.add_argument(f"--{k}-tif"); ap.add_argument(f"--{k}-las")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", type=int, default=1200)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--pretrained", default="outdoor")
    ap.add_argument("--device", default=None)
    ap.add_argument("--coh-tol", type=float, default=1.0)
    ap.add_argument("--cell", type=float, default=30.0)
    ap.add_argument("--scale-m", type=float, default=20.0)
    ap.add_argument("--pad-m", type=float, default=3.0)
    ap.add_argument("--name", default="fig4_loftr_ndvi_3campaigns")
    a = ap.parse_args()
    os.makedirs(a.cache_dir, exist_ok=True); os.makedirs(a.out, exist_ok=True)

    data = {}
    for (tag, lab), key in zip(CAMPS, ("pre", "post", "recov")):
        cp = os.path.join(a.cache_dir, f"loftr_matches_{tag}.npz")
        if os.path.isfile(cp):
            data[tag] = dict(np.load(cp)); print(f"{lab}: matches read from {cp}")
        else:
            tif, las = getattr(a, f"{key}_tif"), getattr(a, f"{key}_las")
            if not tif or not las:
                raise SystemExit(f"{lab}: no cache and no --{key}-tif/--{key}-las")
            print(f"--- {lab} ---", flush=True)
            data[tag] = compute(tif, las, a)
            np.savez_compressed(cp, **data[tag])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})

    # common window in map coordinates: union of the footprints of the point clouds
    wx0 = wy0 = np.inf; wx1 = wy1 = -np.inf
    for tag, _ in CAMPS:
        d = data[tag]; rmin, rmax, cmin, cmax = [int(v) for v in d["foot"]]
        l, t, cx, cy = float(d["left"]), float(d["top"]), float(d["cx"]), float(d["cy"])
        wx0, wx1 = min(wx0, l + cmin * cx), max(wx1, l + (cmax + 1) * cx)
        wy0, wy1 = min(wy0, t - (rmax + 1) * cy), max(wy1, t - rmin * cy)
    wx0 -= a.pad_m; wx1 += a.pad_m; wy0 -= a.pad_m; wy1 += a.pad_m
    asp = (wy1 - wy0) / (wx1 - wx0)

    W = 9.6
    pw = (W - 0.9) / 3
    H = pw * asp + 1.25
    fig = plt.figure(figsize=(W, H))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1, 1, 1, 0.04], wspace=0.04,
                  left=0.01, right=0.93, top=1 - 0.5 / H, bottom=0.62 / H)
    sc = None
    for j, (tag, lab) in enumerate(CAMPS):
        d = data[tag]; ax = fig.add_subplot(gs[0, j])
        l, t, cx, cy = float(d["left"]), float(d["top"]), float(d["cx"]), float(d["cy"])
        ny, nx = d["ndvi"].shape
        ax.imshow(np.ma.masked_invalid(d["ndvi"]), cmap="RdYlGn", vmin=-0.1, vmax=0.9,
                  extent=(l, l + nx * cx, t - ny * cy, t), interpolation="nearest")
        x = l + d["k0"][:, 0] * cx; y = t - d["k0"][:, 1] * cy; coh = d["coh"].astype(bool)
        ax.scatter(x[~coh], y[~coh], marker="x", s=9, c="black", linewidths=0.5)
        sc = ax.scatter(x[coh], y[coh], c=d["cf"][coh], s=6, cmap="viridis", vmin=a.conf, vmax=1.0,
                        edgecolors="white", linewidths=0.2)
        ax.set_xlim(wx0, wx1); ax.set_ylim(wy0, wy1); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"({'abc'[j]}) {lab}", fontsize=12)
        L = a.scale_m
        bx, by = wx1 - 0.05 * (wx1 - wx0) - L, wy0 + 0.05 * (wy1 - wy0)
        ax.plot([bx, bx + L], [by, by], color="white", lw=5, solid_capstyle="butt", zorder=8)
        ax.plot([bx, bx + L], [by, by], color="black", lw=2.5, solid_capstyle="butt", zorder=9)
        ax.text(bx + L / 2, by + 0.015 * (wy1 - wy0), f"{a.scale_m:g} m", ha="center", va="bottom", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=10)
    cax = fig.add_subplot(gs[0, 3]); cb = fig.colorbar(sc, cax=cax)
    cb.set_label("LoFTR confidence", fontsize=10); cb.ax.tick_params(labelsize=9)
    hs = [Line2D([0], [0], marker="x", color="black", lw=0, ms=5, label="inconsistent with the median shift"),
          Line2D([0], [0], marker="o", color=plt.cm.viridis(0.6), lw=0, ms=5, label=f"within {a.coh_tol:.1f} m of the median shift")]
    fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.46, 0.0))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"{a.name}.{ext}"), dpi=300)
    print("figure:", os.path.join(a.out, f"{a.name}.png"))


if __name__ == "__main__":
    main()
