#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure: extent of the CPD correction over the selected model, as maps (top) and histograms (bottom).
For each campaign it reads the cloud fused with the selected model (<camp>_final.las) and the one fused with CPD
(<camp>_final__modelo_cpd_no_rigido.las), both written by `pipeline --export-all-models` (same points, same order), computes the
horizontal distance between the two positions of every point and maps its mean per cell of --cell metres.
Same crop (area common to the three campaigns), same colour scale and a scale bar in the three panels.
Usage (Anaconda Prompt, tiflas, from the repository folder):
  python scripts\\figure_cpd_extent.py [--root results\\models] [--out results\\discussion_models] [--cell 1.0] [--letters]
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

CAMPS = [("preburn", "Pre-burn"), ("postburn", "Post-burn"), ("recovery", "Recovery")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdbd6"


def read_xy(path):
    import laspy
    las = laspy.read(path)
    return np.asarray(las.x), np.asarray(las.y)


def cell_means(x, y, d, x0, y0, nx, ny, cell):
    ix = np.floor((x - x0) / cell).astype(np.int64)
    iy = np.floor((y - y0) / cell).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    idx = iy[ok] * nx + ix[ok]
    s = np.bincount(idx, weights=d[ok], minlength=nx * ny)
    n = np.bincount(idx, minlength=nx * ny)
    m = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return m.reshape(ny, nx), n.reshape(ny, nx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("..", "results", "models"))
    ap.add_argument("--out", default=os.path.join("..", "results", "discussion_models"))
    ap.add_argument("--cell", type=float, default=1.0, help="map cell size (m)")
    ap.add_argument("--vmax", type=float, default=0.3, help="top of the colour scale (m)")
    ap.add_argument("--scalebar", type=float, default=20.0, help="scale bar length (m)")
    ap.add_argument("--letters", action="store_true")
    a = ap.parse_args()

    data = {}
    for k, _ in CAMPS:
        xs, ys = read_xy(os.path.join(a.root, f"{k}_final.las"))
        xc, yc = read_xy(os.path.join(a.root, f"{k}_final__modelo_cpd_no_rigido.las"))
        if xs.shape != xc.shape:
            raise SystemExit(f"{k}: the two clouds do not have the same number of points")
        data[k] = (xs, ys, np.hypot(xc - xs, yc - ys))
        print(f"{k}: {xs.size:,} points, mean displacement {data[k][2].mean():.3f} m, max {data[k][2].max():.3f} m", flush=True)

    # area common to the three campaigns
    x0 = max(v[0].min() for v in data.values()); x1 = min(v[0].max() for v in data.values())
    y0 = max(v[1].min() for v in data.values()); y1 = min(v[1].max() for v in data.values())
    nx, ny = int(np.ceil((x1 - x0) / a.cell)), int(np.ceil((y1 - y0) / a.cell))

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "savefig.dpi": 300, "font.size": 11, "text.color": INK, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6), gridspec_kw={"height_ratios": [1.25, 1]})
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    im = None
    hbins = np.linspace(0, 0.9, 91)
    for j, (k, lab) in enumerate(CAMPS):
        x, y, d = data[k]
        m, n = cell_means(x, y, d, x0, y0, nx, ny, a.cell)
        ax = axes[0, j]
        im = ax.imshow(m, origin="lower", extent=(0, nx * a.cell, 0, ny * a.cell), cmap=cmap, vmin=0, vmax=a.vmax,
                       interpolation="nearest")
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        t = ("(" + "abc"[j] + ") " if a.letters else "") + lab
        ax.set_title(t, loc="left", fontsize=13, fontweight="bold")
        bx, by = 0.04 * nx * a.cell, 0.05 * ny * a.cell
        ax.plot([bx, bx + a.scalebar], [by, by], color="black", lw=3, solid_capstyle="butt")
        ax.text(bx + a.scalebar / 2, by + 0.015 * ny * a.cell, f"{a.scalebar:g} m", ha="center", va="bottom", fontsize=10)
        valid = ~np.isnan(m)
        print(f"{k}: share of {a.cell:g} m cells above 0.09 m: {100 * np.mean(m[valid] > 0.09):.1f}%", flush=True)
        # histogram of the displacement of every point
        hb = axes[1, j]
        h, _ = np.histogram(np.clip(d, 0, hbins[-1] - 1e-9), bins=hbins)
        share = np.where(h > 0, h / d.size, np.nan)
        hb.step(0.5 * (hbins[1:] + hbins[:-1]), share, where="mid", color="#e87ba4", lw=1.8)
        hb.axvline(0.09, color=INK2, ls="--", lw=1)
        hb.set_yscale("log"); hb.set_ylim(1e-7, 1); hb.set_xlim(0, hbins[-1])
        hb.yaxis.set_minor_locator(NullLocator())   # no minor tick marks on the logarithmic axis
        hb.grid(color=GRID, lw=0.6); hb.set_axisbelow(True)
        for s in ("top", "right"):
            hb.spines[s].set_visible(False)
        hb.set_xlabel("Horizontal displacement added by CPD (m)")
        if j == 0:
            hb.set_ylabel("Share of points per bin")
        else:
            hb.tick_params(axis="y", labelleft=False)
        pin = 100 * np.mean(d < 0.09)
        print(f"{k}: {pin:.1f}% of points moved less than 0.09 m, 99th percentile {np.percentile(d, 99):.3f} m", flush=True)
    cb = fig.colorbar(im, ax=axes[0, :], orientation="horizontal", fraction=0.05, pad=0.03, extend="max")
    cb.set_label(f"Mean horizontal displacement added by CPD per {a.cell:g} m cell (m)")
    os.makedirs(a.out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"fig_cpd_extent.{ext}"), bbox_inches="tight", facecolor="white")
    print("figure:", os.path.join(a.out, "fig_cpd_extent.png"))


if __name__ == "__main__":
    main()
