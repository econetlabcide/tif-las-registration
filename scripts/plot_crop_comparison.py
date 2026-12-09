#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Top-view figure that compares an ORIGINAL point cloud with the CROPPED one used in the study.

The original cloud is drawn in grey-blue and the cropped one in orange on top of it, so the part that was
removed by the polygon stays visible as a grey-blue ring. Both clouds are thinned with the SAME random fraction
(so the drawn densities are comparable) and only the thinned points are kept in memory, which allows
clouds of tens of millions of points (read in chunks, nothing is loaded whole).

The figure legend and the console report give, for each cloud: number of points, bounding-box area and the
"area covered by points" (area of the occupied cells of a square grid, 1 m by default). The cell size is
printed because that number depends on it.

Usage (from the repository root)
  python scripts/plot_crop_comparison.py --original original.las --cropped cropped.las --out crop_pre.png --title "Pre-burn campaign"

Only needs laspy, numpy and matplotlib (all of them already in the tiflas environment).
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from matplotlib.lines import Line2D

C_ORIGINAL = "#9db4c8"   # grey-blue
C_CROPPED = "#d95f02"    # orange (colour-blind friendly against the grey-blue)


def scan_cloud(path, keep_fraction, cell_m, chunk=2_000_000, seed=0):
    """Reads the file in chunks. Returns thinned XY, number of points, bounding box and occupied-cell count."""
    import laspy
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    cells = set()
    xmin = ymin = np.inf
    xmax = ymax = -np.inf
    n_seen = 0
    with laspy.open(path) as f:
        n_total = int(f.header.point_count)
        try:
            crs = f.header.parse_crs()
            crs_txt = crs.to_string() if crs is not None else "not stored in the file"
        except Exception:  # noqa
            crs_txt = "not readable"
        for pts in f.chunk_iterator(chunk):
            x = np.asarray(pts.x, dtype=np.float64)
            y = np.asarray(pts.y, dtype=np.float64)
            n_seen += x.size
            xmin, xmax = min(xmin, x.min()), max(xmax, x.max())
            ymin, ymax = min(ymin, y.min()), max(ymax, y.max())
            sel = rng.random(x.size) < keep_fraction
            xs.append(x[sel])
            ys.append(y[sel])
            ids = (np.floor(x / cell_m).astype(np.int64) << 32) + np.floor(y / cell_m).astype(np.int64)
            cells.update(np.unique(ids).tolist())
            print(f"  {os.path.basename(path)}: {n_seen:,} / {n_total:,} points", end="\r", flush=True)
    print()
    return dict(x=np.concatenate(xs), y=np.concatenate(ys), n=n_seen, crs=crs_txt,
                bbox=(xmin, ymin, xmax, ymax),
                bbox_ha=(xmax - xmin) * (ymax - ymin) / 1e4,
                covered_ha=len(cells) * cell_m ** 2 / 1e4)


def count_points(path):
    import laspy
    with laspy.open(path) as f:
        return int(f.header.point_count)


def add_north_arrow_and_scale(ax, bar_m):
    ax.annotate("N", xy=(0.95, 0.93), xytext=(0.95, 0.80), xycoords="axes fraction",
                ha="center", va="bottom", fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5))
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xb = x0 + 0.04 * (x1 - x0)
    yb = y0 + 0.05 * (y1 - y0)
    ax.plot([xb, xb + bar_m], [yb, yb], color="black", lw=3, solid_capstyle="butt")
    ax.text(xb + bar_m / 2, yb + 0.012 * (y1 - y0), f"{bar_m:g} m", ha="center", va="bottom", fontsize=9)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", required=True, help="Original point cloud (LAS).")
    ap.add_argument("--cropped", required=True, help="Cropped point cloud used in the study (LAS).")
    ap.add_argument("--out", default="crop_comparison.png", help="Output image (png, pdf or svg).")
    ap.add_argument("--title", default=None)
    ap.add_argument("--target-points", type=int, default=600_000,
                    help="Approximate number of points drawn for the ORIGINAL cloud. The cropped cloud uses the "
                         "same fraction, so the drawn densities are comparable. Default 600000.")
    ap.add_argument("--cell", type=float, default=1.0,
                    help="Cell size (m) of the grid used for the 'area covered by points'. Default 1 m.")
    ap.add_argument("--point-size", type=float, default=0.4, help="Marker size. Default 0.4.")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args(argv)

    n_orig = count_points(a.original)
    frac = min(1.0, a.target_points / max(1, n_orig))
    print(f"Fraction of points drawn in both clouds: {100 * frac:.2f} %")
    print("Reading the original cloud...")
    o = scan_cloud(a.original, frac, a.cell)
    print("Reading the cropped cloud...")
    c = scan_cloud(a.cropped, frac, a.cell, seed=1)

    # Sanity check: a cropped cloud must lie inside the original one. If not, one of the two files was saved
    # with a coordinate shift (e.g. by CloudCompare) and the figure would be misleading.
    ox0, oy0, ox1, oy1 = o["bbox"]
    cx0, cy0, cx1, cy1 = c["bbox"]
    tol = 1.0
    inside = (cx0 >= ox0 - tol and cy0 >= oy0 - tol and cx1 <= ox1 + tol and cy1 <= oy1 + tol)
    if not inside:
        print("WARNING: the cropped cloud is NOT inside the bounding box of the original one. "
              "The two files are probably in different coordinate systems or one has a global shift. "
              "The figure is not meaningful until that is solved.")

    print()
    print(f"{'':10s}{'points':>14s}{'bbox (ha)':>12s}{'covered (ha)':>14s}   CRS")
    for name, d in (("original", o), ("cropped", c)):
        print(f"{name:10s}{d['n']:>14,d}{d['bbox_ha']:>12.2f}{d['covered_ha']:>14.2f}   {d['crs']}")
    print(f"Covered area = occupied cells of {a.cell:g} m. "
          f"Cropped / original: {100 * c['n'] / o['n']:.1f} % of the points, "
          f"{100 * c['covered_ha'] / o['covered_ha']:.1f} % of the covered area.")

    fig, ax = plt.subplots(figsize=(7.5, 7.0))
    ax.scatter(o["x"], o["y"], s=a.point_size, c=C_ORIGINAL, linewidths=0, rasterized=True)
    ax.scatter(c["x"], c["y"], s=a.point_size, c=C_CROPPED, linewidths=0, rasterized=True)
    ax.set_aspect("equal", adjustable="box")
    pad = 0.03 * max(ox1 - ox0, oy1 - oy0)
    ax.set_xlim(ox0 - pad, ox1 + pad)
    ax.set_ylim(oy0 - pad, oy1 + pad)
    for axis in (ax.xaxis, ax.yaxis):
        fmt = ScalarFormatter(useOffset=False)
        fmt.set_scientific(False)
        axis.set_major_formatter(fmt)
    ax.tick_params(labelsize=8)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    if a.title:
        ax.set_title(a.title)
    span = max(ox1 - ox0, oy1 - oy0)
    add_north_arrow_and_scale(ax, bar_m=float(10 ** np.floor(np.log10(span / 4))))
    handles = [
        Line2D([0], [0], marker="o", ls="", color=C_ORIGINAL, markersize=7,
               label=f"Original "),
        Line2D([0], [0], marker="o", ls="", color=C_CROPPED, markersize=7,
               label=f"Cropped "),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=9, frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi)
    print(f"Figure written to: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
