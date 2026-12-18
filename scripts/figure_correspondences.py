#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Figure of the correspondences used in the fit: the three campaigns in ONE figure,
each panel labelled with its campaign, with a scale bar and the SAME crop (the area common to the
three point clouds).

The correspondences are not stored by the pipeline, so there are two steps:

  1) capture: runs the pipeline of ONE campaign with the same settings as run_combos.py, but stops at
     the moment the pipeline draws its own control-point figure (stage 17): fusion, LAS writing and the
     rest of the plots are never executed. It saves the correspondences and the NDVI background in a
     small .npz. (Matching is the slow part: minutes per campaign.)
  2) plot: reads the three .npz files and draws the combined figure. It can be repeated as many times
     as wanted without running anything else.

Usage (from the repository root, environment tiflas):
  python scripts\\figure_correspondences.py capture --campaign preburn --tif "<ndvi pre>.tif" ^
      --las "<PRE>.las" --out "<dir>\\corr_preburn.npz"
  (same for postburn and recovery)
  python scripts\\figure_correspondences.py plot --pre "<dir>\\corr_preburn.npz" ^
      --post "<dir>\\corr_postburn.npz" --recov "<dir>\\corr_recovery.npz" ^
      --las-pre "<PRE>.las" --las-post "<POST>.las" --las-recov "<RECOV>.las" --out "<dir>\\fig_correspondences.png"
"""
import argparse
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _Stop(BaseException):
    """Stops the pipeline once the correspondences have been captured."""


# ------------------------------------------------------------------ capture --
def capture(a):
    from run_combos import CAMPAIGNS, COMMON
    from tif_las_registration import pipeline, visualization

    store = {}

    def grab(tif_ndvi, tif_valid, grid, xy_tif_all, inlier_mask, out_path):
        t = grid.transform
        store.update(ndvi=np.asarray(tif_ndvi, np.float32), valid=np.asarray(tif_valid, bool),
                     transform=np.array([t.a, t.b, t.c, t.d, t.e, t.f], float),
                     xy=np.asarray(xy_tif_all, float), inl=np.asarray(inlier_mask, bool))
        raise _Stop()

    noop = lambda *x, **k: None  # noqa: E731
    for name in dir(visualization):
        if name.startswith("plot_"):
            setattr(visualization, name, noop)
    visualization.plot_control_points = grab

    tmp = tempfile.mkdtemp(prefix="corr_")
    common = [c for c in COMMON if c != "--try-cpd"]
    argv = (["--tif", a.tif, "--las", a.las, "--out", os.path.join(tmp, "unused.las"),
             "--viz-dir", tmp] + common + CAMPAIGNS[a.campaign])
    try:
        pipeline.main(argv)
    except _Stop:
        pass
    if not store:
        sys.exit("The pipeline ended without reaching the control-point figure (the registration "
                 "may have been aborted). Review the output above.")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, campaign=a.campaign, **store)
    print(f"Saved {a.out}: {int(store['inl'].sum())} correspondences")


# --------------------------------------------------------------------- plot --
def las_bounds(path):
    import laspy
    with laspy.open(path) as f:
        h = f.header
        return h.mins[0], h.maxs[0], h.mins[1], h.maxs[1]


def common_extent(boxes, margin):
    x0 = max(b[0] for b in boxes)
    x1 = min(b[1] for b in boxes)
    y0 = max(b[2] for b in boxes)
    y1 = min(b[3] for b in boxes)
    if x1 <= x0 or y1 <= y0:
        sys.exit("The point clouds do not share an area.")
    return x0 - margin, x1 + margin, y0 - margin, y1 + margin


def footprint_las(path, step=25, chunk=5_000_000):
    """Convex hull of a point cloud (sampled), as an (n, 2) array of vertices."""
    import laspy
    from scipy.spatial import ConvexHull
    xs, ys = [], []
    with laspy.open(path) as f:
        for pts in f.chunk_iterator(chunk):
            xs.append(np.asarray(pts.x)[::step])
            ys.append(np.asarray(pts.y)[::step])
    p = np.column_stack([np.concatenate(xs), np.concatenate(ys)])
    return p[ConvexHull(p).vertices]


def clip_convex(subject, clip):
    """Sutherland-Hodgman: intersection of two convex polygons (counter-clockwise)."""
    def ccw(p):
        a = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
        return p if a > 0 else p[::-1]
    out = [tuple(v) for v in ccw(np.asarray(subject, float))]
    c = ccw(np.asarray(clip, float))
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        inp, out = out, []
        if not inp:
            break

        def inside(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

        def cross(p, q):
            x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
            x3, y3, x4, y4 = a[0], a[1], b[0], b[1]
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            if inside(q):
                if not inside(p):
                    out.append(cross(p, q))
                out.append(q)
            elif inside(p):
                out.append(cross(p, q))
    return np.array(out)


def common_polygon(a):
    """Area common to the three point clouds (cached next to the output figure)."""
    cache = os.path.splitext(a.out)[0] + "_footprint.npy"
    if os.path.isfile(cache):
        return np.load(cache)
    hulls = [footprint_las(p) for p in (a.las_pre, a.las_post, a.las_recov)]
    poly = hulls[0]
    for h in hulls[1:]:
        poly = clip_convex(poly, h)
    np.save(cache, poly)
    return poly


def scale_bar(ax, ext, length_m):
    x0, x1, y0, y1 = ext
    bx = x0 + 0.04 * (x1 - x0)
    by = y0 + 0.05 * (y1 - y0)
    ax.plot([bx, bx + length_m], [by, by], color="white", lw=5, solid_capstyle="butt", zorder=5)
    ax.plot([bx, bx + length_m], [by, by], color="black", lw=2.5, solid_capstyle="butt", zorder=6)
    ax.text(bx + length_m / 2, by + 0.025 * (y1 - y0), f"{length_m:g} m", ha="center", va="bottom",
            fontsize=10, color="black",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=7)


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})

    items = [("Pre-burn", a.pre), ("Post-burn", a.post), ("Recovery", a.recov)]
    poly = None
    if a.polygon_xy:
        poly = np.loadtxt(a.polygon_xy)
    elif not a.extent and not a.no_clip:
        poly = common_polygon(a)
    if a.extent:
        ext = tuple(a.extent)
    elif poly is not None:
        ext = (poly[:, 0].min() - a.margin, poly[:, 0].max() + a.margin,
               poly[:, 1].min() - a.margin, poly[:, 1].max() + a.margin)
    else:
        boxes = [las_bounds(p) for p in (a.las_pre, a.las_post, a.las_recov)]
        ext = common_extent(boxes, a.margin)

    letters = "abc" if a.letters else None
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)
    for k, (ax, (label, path)) in enumerate(zip(axes, items)):
        z = np.load(path, allow_pickle=False)
        t = z["transform"]
        nrow, ncol = z["ndvi"].shape
        left, top = t[2], t[5]
        right, bottom = left + t[0] * ncol, top + t[4] * nrow
        bg = np.where(z["valid"], z["ndvi"], np.nan)
        im = ax.imshow(bg, cmap="gray", vmin=-0.2, vmax=1.0, extent=(left, right, bottom, top),
                       interpolation="nearest")
        if poly is not None:
            from matplotlib.patches import Polygon as MplPolygon
            im.set_clip_path(MplPolygon(poly, closed=True, transform=ax.transData))
            ax.add_patch(MplPolygon(poly, closed=True, fill=False, ec="black", lw=1.0, zorder=3))
        xy, inl = z["xy"], z["inl"]
        ax.scatter(xy[inl, 0], xy[inl, 1], s=a.dot, c="lime", edgecolors="black", linewidths=0.3,
                   label="Correspondences used (" + f"{int(inl.sum()):,}".replace(",", " ") + ")", zorder=4)
        if (~inl).any():
            ax.scatter(xy[~inl, 0], xy[~inl, 1], s=a.dot, c="red", edgecolors="black", linewidths=0.3,
                       label="Rejected (" + f"{int((~inl).sum()):,}".replace(",", " ") + ")", zorder=4)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        title = f"({letters[k]}) {label}" if letters else label
        ax.set_title(title, fontsize=13)
        scale_bar(ax, ext, a.scale_m)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.savefig(a.out, dpi=300)
    print("Figure saved in", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--campaign", required=True, choices=["preburn", "postburn", "recovery"])
    c.add_argument("--tif", required=True)
    c.add_argument("--las", required=True)
    c.add_argument("--out", required=True)
    p = sub.add_parser("plot")
    p.add_argument("--pre", required=True)
    p.add_argument("--post", required=True)
    p.add_argument("--recov", required=True)
    p.add_argument("--las-pre")
    p.add_argument("--las-post")
    p.add_argument("--las-recov")
    p.add_argument("--extent", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                   help="Crop in the CRS of the orthomosaic (default: area common to the three clouds)")
    p.add_argument("--margin", type=float, default=3.0, help="Margin around the common area (m)")
    p.add_argument("--no-clip", action="store_true", help="Do not clip the orthomosaic to the common footprint")
    p.add_argument("--polygon-xy", help="Text file with x y per row: polygon to clip to (instead of the footprint)")
    p.add_argument("--scale-m", type=float, default=20.0, help="Length of the scale bar (m)")
    p.add_argument("--dot", type=float, default=14.0, help="Marker size")
    p.add_argument("--letters", action="store_true", help="Add (a), (b), (c) to the panel titles")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "capture":
        capture(a)
    else:
        if not a.extent and not a.polygon_xy and not (a.las_pre and a.las_post and a.las_recov):
            sys.exit("Give --las-pre/--las-post/--las-recov or --extent.")
        plot(a)


if __name__ == "__main__":
    main()
