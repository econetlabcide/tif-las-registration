#!/usr/bin/env python3
"""Figure of the displacement applied to the point cloud: overview and zoom, one panel per campaign.

For each campaign the script takes the point cloud BEFORE and AFTER the registration (same points, same order),
and the NDVI orthomosaic of that campaign, and draws:

  * zoom figure: a square window of --size metres centred on --center (easting northing, same CRS as the
    LAS). The background is the NDVI. The lines are the boundary of a mask derived from the RGB colour of
    the point cloud itself: grid cells (--cell metres) whose smoothed mean greenness G/(R+G+B) is below a
    threshold, i.e. the bare track. The same mask is drawn for the cloud before (orange) and after (blue)
    the correction, with the threshold fixed by the "before" cloud, so any separation between the two lines is
    the displacement applied. Only the connected region with the largest north-south extent is drawn (a
    track), so closed loops are holes or the outline of that region where it ends inside the window.
  * overview figure (optional): the whole scene on the NDVI, the footprint of the point cloud and the zoom
    window.

The lines are a visual aid built from the same RGB signal that the registration uses; they are not an
independent validation of the accuracy. The local mean shift inside the window is printed on each panel
(the registration may include rotation/scale, so the shift varies across the plot; the overall range is
printed on the console).

The threshold is the lowest of the percentiles in --percentiles (of the greenness inside the window) for
which the region reaches 85 % of the window height. Pass a single value to force it.

Usage (from the repository root)
  python scripts/figure_displacement_zoom.py \\
      --campaign "Pre-burn"  pre_before.las  pre_after.las  pre_ndvi.tif \\
      --campaign "Post-burn" post_before.las post_after.las post_ndvi.tif \\
      --campaign "Recovery"  rec_before.las  rec_after.las  rec_ndvi.tif \\
      --center 685726 4372537 --size 22 \\
      --out-zoom fig_displacement_zoom.png --out-overview fig_displacement_overview.png

The point clouds are read in chunks (nothing is loaded whole). Needs numpy, scipy, scikit-image, rasterio,
laspy and matplotlib (all already required by the pipeline). The point clouds must carry RGB.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402
from matplotlib.patches import Rectangle             # noqa: E402
import laspy                                         # noqa: E402
import rasterio                                      # noqa: E402
from rasterio.windows import from_bounds             # noqa: E402
from scipy.ndimage import gaussian_filter            # noqa: E402
from skimage.measure import label, regionprops       # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
C_BEFORE, C_AFTER = "#E4572E", "#00B4D8"


# --------------------------------------------------------------------------- point clouds --
def scan_las(before, after, win, cell, fp_cell, chunk=2_000_000):
    """One pass over the two clouds. Returns the greenness grids inside the window, the shift statistics and
    the occupancy grid (footprint) of the corrected cloud."""
    x0, x1, y0, y1 = win
    nx, ny = int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))
    pad = 1.0
    with laspy.open(before) as rb, laspy.open(after) as ra:
        if rb.header.point_count != ra.header.point_count:
            raise SystemExit(f"{before} and {after} have a different number of points: the displacement "
                             "can only be measured if both files hold the same points in the same order.")
        names = set(rb.header.point_format.dimension_names)
        if not {"red", "green", "blue"} <= names:
            raise SystemExit(f"{before} has no RGB colour.")
        mins, maxs = ra.header.mins, ra.header.maxs
        fx0, fy0 = np.floor(mins[0]), np.floor(mins[1])
        fnx = int(np.ceil((maxs[0] - fx0) / fp_cell)) + 1
        fny = int(np.ceil((maxs[1] - fy0) / fp_cell)) + 1
        occ = np.zeros(fnx * fny, bool)
        s_b, s_a = np.zeros(nx * ny), np.zeros(nx * ny)
        c_b, c_a = np.zeros(nx * ny), np.zeros(nx * ny)
        n = 0
        sum_w = np.zeros(2)
        n_w = 0
        dmin, dmax, dsum = np.inf, 0.0, 0.0
        for pb, pa in zip(rb.chunk_iterator(chunk), ra.chunk_iterator(chunk)):
            xb, yb = np.asarray(pb.x), np.asarray(pb.y)
            xa, ya = np.asarray(pa.x), np.asarray(pa.y)
            d = np.hypot(xa - xb, ya - yb)
            dmin, dmax, dsum, n = min(dmin, d.min()), max(dmax, d.max()), dsum + d.sum(), n + d.size
            ix = np.floor((xa - fx0) / fp_cell).astype(int)
            iy = np.floor((ya - fy0) / fp_cell).astype(int)
            occ[iy * fnx + ix] = True
            for (x, y, p, s, c) in ((xb, yb, pb, s_b, c_b), (xa, ya, pa, s_a, c_a)):
                m = (x >= x0 - pad) & (x < x1 + pad) & (y >= y0 - pad) & (y < y1 + pad)
                if not m.any():
                    continue
                r, g, b = (np.asarray(getattr(p, k))[m].astype(float) for k in ("red", "green", "blue"))
                gr = g / np.maximum(r + g + b, 1)
                ix = np.floor((x[m] - x0) / cell).astype(int)
                iy = np.floor((y[m] - y0) / cell).astype(int)
                ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
                k = iy[ok] * nx + ix[ok]
                s += np.bincount(k, gr[ok], nx * ny)
                c += np.bincount(k, minlength=nx * ny)
            mw = (xb >= x0) & (xb < x1) & (yb >= y0) & (yb < y1)
            sum_w += [(xa - xb)[mw].sum(), (ya - yb)[mw].sum()]
            n_w += int(mw.sum())
    shift = (sum_w / max(n_w, 1)) if n_w else np.array([np.nan, np.nan])
    sig = 5  # smoothing of the greenness, in cells
    grids = []
    for s, c in ((s_b, c_b), (s_a, c_a)):
        S = gaussian_filter(s.reshape(ny, nx), sig)
        C = gaussian_filter(c.reshape(ny, nx), sig)
        G = S / np.maximum(C, 1e-6)
        G[C < 0.05] = np.nan
        grids.append(G)
    stats = dict(shift=shift, n_window=n_w, d_min=dmin, d_mean=dsum / n, d_max=dmax)
    return grids, stats, (occ.reshape(fny, fnx), fx0, fy0), (mins[:2], maxs[:2])


def pick_threshold(G, percentiles):
    """Smallest percentile for which a low-greenness region spans 85 % of the window height."""
    ny = G.shape[0]
    chosen = None
    for pc in percentiles:
        th = np.nanpercentile(G, pc)
        lab = label(np.nan_to_num(G, nan=np.inf) < th)
        if lab.max() == 0:
            continue
        rp = max(regionprops(lab), key=lambda r: r.bbox[2] - r.bbox[0])
        chosen = (pc, th)
        if rp.bbox[2] - rp.bbox[0] >= 0.85 * ny:
            break
    if chosen is None:
        raise SystemExit("No low-greenness region found in the window: move --center or change --percentiles.")
    return chosen


def tallest_region(G, th):
    lab = label(np.nan_to_num(G, nan=np.inf) < th)
    big = max(regionprops(lab), key=lambda r: r.bbox[2] - r.bbox[0]).label
    return (lab == big).astype(float)


# --------------------------------------------------------------------------------- raster --
def read_ndvi(tif, bounds, px):
    """NDVI inside bounds, averaged to a pixel of ~px metres (boundless, NaN where there is no data)."""
    x0, x1, y0, y1 = bounds
    nx, ny = int(round((x1 - x0) / px)), int(round((y1 - y0) / px))
    with rasterio.open(tif) as s:
        w = from_bounds(x0, y0, x1, y1, s.transform)
        nd = s.read(1, window=w, out_shape=(ny, nx), boundless=True, fill_value=-10000,
                    resampling=rasterio.enums.Resampling.average).astype(float)
    nd[nd < -1] = np.nan
    return nd


def scale_bar(ax, x0, y0, length, text):
    ax.plot([x0, x0 + length], [y0, y0], color="k", lw=3.5, solid_capstyle="butt")
    ax.plot([x0, x0 + length], [y0, y0], color="w", lw=1.5, solid_capstyle="butt")
    ax.text(x0 + length / 2, y0 + 0.012 * (ax.get_ylim()[1] - ax.get_ylim()[0]), text, ha="center",
            va="bottom", fontsize=8, color="w", bbox=dict(fc="k", ec="none", alpha=.55, pad=1.2))


# ----------------------------------------------------------------------------------- main --
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", nargs=4, action="append", required=True,
                    metavar=("NAME", "LAS_BEFORE", "LAS_AFTER", "NDVI_TIF"),
                    help="repeat once per campaign (panel order = order given)")
    ap.add_argument("--center", nargs=2, type=float, required=True, metavar=("E", "N"),
                    help="centre of the zoom window (easting northing, CRS of the LAS)")
    ap.add_argument("--size", type=float, default=22.0, help="side of the zoom window, metres (default 22)")
    ap.add_argument("--cell", type=float, default=0.1, help="grid cell of the greenness, metres (default 0.1)")
    ap.add_argument("--percentiles", type=float, nargs="+", default=[12, 15, 18, 22, 26],
                    help="candidate percentiles for the greenness threshold (default 12 15 18 22 26)")
    ap.add_argument("--out-zoom", required=True, help="output image of the zoom (png/pdf; a pdf is also saved)")
    ap.add_argument("--out-overview", default=None, help="output image of the overview (optional)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--footprint-cell", type=float, default=2.0, help="cell of the footprint outline, metres")
    ap.add_argument("--overview-margin", type=float, default=10.0, help="margin around the cloud, metres")
    ap.add_argument("--overview-px", type=float, default=0.5, help="pixel of the overview NDVI, metres")
    a = ap.parse_args(argv)

    cx, cy = a.center
    h = a.size / 2
    win = (cx - h, cx + h, cy - h, cy + h)
    ncamp = len(a.campaign)
    letters = "abcdefghij"

    results = []
    for name, lb, la, tif in a.campaign:
        for f in (lb, la, tif):
            if not os.path.exists(f):
                raise SystemExit(f"File not found: {f}")
        print(f"[{name}] reading point clouds...")
        grids, st, fp, bb = scan_las(lb, la, win, a.cell, a.footprint_cell)
        pc, th = pick_threshold(grids[0], a.percentiles)
        print(f"[{name}] window shift dE={st['shift'][0]:+.3f} dN={st['shift'][1]:+.3f} m "
              f"(|d|={np.hypot(*st['shift']):.3f} m, {st['n_window']} points) | whole cloud |d| min/mean/max = "
              f"{st['d_min']:.3f}/{st['d_mean']:.3f}/{st['d_max']:.3f} m | greenness percentile {pc:g}")
        results.append(dict(name=name, tif=tif, grids=grids, th=th, st=st, fp=fp, bb=bb))

    # ---- zoom ----
    nx = int(round(a.size / a.cell))
    X = np.linspace(win[0], win[1], nx)
    Y = np.linspace(win[2], win[3], nx)
    fig, axs = plt.subplots(1, ncamp, figsize=(3.5 * ncamp, 4.0), squeeze=False)
    for i, (ax, r) in enumerate(zip(axs[0], results)):
        nd = read_ndvi(r["tif"], win, a.cell)
        ax.imshow(nd, origin="lower", extent=win, cmap="gray",
                  vmin=np.nanpercentile(nd, 2), vmax=np.nanpercentile(nd, 98))
        for G, c, lw in ((r["grids"][0], C_BEFORE, 1.6), (r["grids"][1], C_AFTER, 1.1)):
            ax.contour(X, Y, tallest_region(G, r["th"]), [0.5], colors=c, linewidths=lw)
        ax.set_xlim(win[0], win[1]); ax.set_ylim(win[2], win[3])
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"({letters[i]}) {r['name']}", fontsize=11, loc="left")
        scale_bar(ax, win[0] + 0.045 * a.size, win[2] + 0.055 * a.size, 5.0, "5 m")
        ax.text(win[1] - 0.02 * a.size, win[3] - 0.02 * a.size, f"local shift {np.hypot(*r['st']['shift']):.2f} m",
                ha="right", va="top", fontsize=9.5, fontweight="bold",
                bbox=dict(fc="w", ec="none", alpha=.85, pad=2.5))
    fig.legend(handles=[Line2D([0], [0], color=C_BEFORE, lw=2, label="Before correction"),
                        Line2D([0], [0], color=C_AFTER, lw=2, label="After correction")],
               loc="lower center", ncol=2, frameon=False, fontsize=10)
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(a.out_zoom, dpi=a.dpi)
    root, ext = os.path.splitext(a.out_zoom)
    if ext.lower() != ".pdf":
        plt.savefig(root + ".pdf")
    plt.close(fig)
    print("saved", a.out_zoom)

    # ---- overview ----
    if a.out_overview:
        lo = np.min([r["bb"][0] for r in results], axis=0) - a.overview_margin
        hi = np.max([r["bb"][1] for r in results], axis=0) + a.overview_margin
        ov = (lo[0], hi[0], lo[1], hi[1])
        fig, axs = plt.subplots(1, ncamp, figsize=(3.6 * ncamp, 3.9), squeeze=False)
        for i, (ax, r) in enumerate(zip(axs[0], results)):
            nd = read_ndvi(r["tif"], ov, a.overview_px)
            ax.imshow(nd, origin="lower", extent=ov, cmap="gray",
                      vmin=np.nanpercentile(nd, 2), vmax=np.nanpercentile(nd, 98))
            occ, fx0, fy0 = r["fp"]
            occ = np.pad(occ, 2)  # empty border so that the outline closes at the edges of the grid
            fx = fx0 + (np.arange(occ.shape[1]) - 1.5) * a.footprint_cell
            fy = fy0 + (np.arange(occ.shape[0]) - 1.5) * a.footprint_cell
            m = gaussian_filter(occ.astype(float), 1.0)
            ax.contour(fx, fy, m, [0.5], colors=C_AFTER, linewidths=1.2)
            ax.add_patch(Rectangle((win[0], win[2]), a.size, a.size, fill=False, ec=C_BEFORE, lw=1.6))
            ax.set_xlim(ov[0], ov[1]); ax.set_ylim(ov[2], ov[3])
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"({letters[i]}) {r['name']}", fontsize=11, loc="left")
            scale_bar(ax, ov[0] + 0.05 * (ov[1] - ov[0]), ov[2] + 0.05 * (ov[3] - ov[2]), 50.0, "50 m")
        fig.legend(handles=[Line2D([0], [0], color=C_AFTER, lw=2, label="Point-cloud footprint"),
                            Line2D([0], [0], color=C_BEFORE, lw=2, label="Zoom window")],
                   loc="lower center", ncol=2, frameon=False, fontsize=10)
        plt.tight_layout(rect=[0, 0.07, 1, 1])
        plt.savefig(a.out_overview, dpi=a.dpi)
        root, ext = os.path.splitext(a.out_overview)
        if ext.lower() != ".pdf":
            plt.savefig(root + ".pdf")
        plt.close(fig)
        print("saved", a.out_overview)


if __name__ == "__main__":
    main()
