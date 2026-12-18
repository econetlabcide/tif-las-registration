#!/usr/bin/env python3
"""Map of the displacement applied to the point cloud by the registration, one panel per campaign.

For each campaign the script compares the point cloud BEFORE and AFTER the registration (same points, same order)
and maps the displacement of each point in the horizontal plane. The points are averaged on a square grid of
--cell metres, so every coloured cell is the mean displacement |d| = sqrt(dE^2 + dN^2) of the points inside it.
All panels share the colour scale, so they can be compared directly. Arrows (optional) show the mean direction
of the displacement; they are drawn --arrow-scale times longer than the real displacement, which is much smaller
than the plot, and the reference arrow in the first panel gives the scale.

A rigid translation gives a uniform colour; rotation or scale in the model (similarity, affine) makes the
displacement vary across the plot.

The mean, minimum and maximum of |d| over the whole cloud are printed on the console and written in each panel.

Usage (from the repository root)
  python scripts/figure_displacement_map.py \\
      --campaign "Pre-burn"  pre_before.las  pre_after.las \\
      --campaign "Post-burn" post_before.las post_after.las \\
      --campaign "Recovery"  rec_before.las  rec_after.las \\
      --out fig_displacement_map.png

The point clouds are read in chunks (nothing is loaded whole). Needs numpy, matplotlib and laspy.
"""
import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import laspy                                         # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"


def scan(before, after, grid, chunk=2_000_000):
    x0, y0, cell, nx, ny = grid
    with laspy.open(before) as rb, laspy.open(after) as ra:
        if rb.header.point_count != ra.header.point_count:
            raise SystemExit(f"{before} and {after} have a different number of points: the displacement can only "
                             "be measured if both files hold the same points in the same order.")
        sdx, sdy, sd, cnt = (np.zeros(nx * ny) for _ in range(4))
        dmin, dmax, dsum, n = np.inf, 0.0, 0.0, 0
        for pb, pa in zip(rb.chunk_iterator(chunk), ra.chunk_iterator(chunk)):
            xb, yb = np.asarray(pb.x), np.asarray(pb.y)
            dx, dy = np.asarray(pa.x) - xb, np.asarray(pa.y) - yb
            d = np.hypot(dx, dy)
            dmin, dmax, dsum, n = min(dmin, d.min()), max(dmax, d.max()), dsum + d.sum(), n + d.size
            ix = np.floor((xb - x0) / cell).astype(int)
            iy = np.floor((yb - y0) / cell).astype(int)
            k = iy * nx + ix
            sdx += np.bincount(k, dx, nx * ny)
            sdy += np.bincount(k, dy, nx * ny)
            sd += np.bincount(k, d, nx * ny)
            cnt += np.bincount(k, minlength=nx * ny)
    return sdx, sdy, sd, cnt, dict(min=dmin, mean=dsum / n, max=dmax)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", nargs=3, action="append", required=True,
                    metavar=("NAME", "LAS_BEFORE", "LAS_AFTER"), help="repeat once per campaign (panel order)")
    ap.add_argument("--out", required=True, help="output image (png/pdf; a pdf is also saved)")
    ap.add_argument("--cell", type=float, default=4.0, help="grid cell, metres (default 4)")
    ap.add_argument("--min-points", type=int, default=50, help="minimum points per cell to draw it (default 50)")
    ap.add_argument("--no-arrows", dest="arrows", action="store_false", help="do not draw the mean direction of the displacement")
    ap.add_argument("--arrow-scale", type=float, default=10.0, help="exaggeration of the arrows (default 10)")
    ap.add_argument("--vmax", type=float, default=None, help="upper end of the colour scale, metres (default: maximum "
                                                            "cell mean over all campaigns)")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args(argv)

    for _, b, f in a.campaign:
        for p in (b, f):
            if not os.path.exists(p):
                raise SystemExit(f"File not found: {p}")
    # common grid from the headers
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for _, b, _f in a.campaign:
        with laspy.open(b) as r:
            lo, hi = np.minimum(lo, r.header.mins[:2]), np.maximum(hi, r.header.maxs[:2])
    cell = a.cell
    x0, y0 = np.floor(lo[0] / cell) * cell, np.floor(lo[1] / cell) * cell
    nx, ny = int(np.ceil((hi[0] - x0) / cell)) + 1, int(np.ceil((hi[1] - y0) / cell)) + 1
    grid = (x0, y0, cell, nx, ny)

    res = []
    for name, b, f in a.campaign:
        print(f"[{name}] reading point clouds...")
        sdx, sdy, sd, cnt, st = scan(b, f, grid)
        ok = cnt >= a.min_points
        m = lambda v: np.where(ok, v / np.maximum(cnt, 1), np.nan).reshape(ny, nx)
        res.append(dict(name=name, d=m(sd), dx=m(sdx), dy=m(sdy), st=st))
        print(f"[{name}] |d| over the whole cloud: min {st['min']:.3f}  mean {st['mean']:.3f}  max {st['max']:.3f} m")

    vmax = a.vmax or float(np.nanmax([np.nanmax(r["d"]) for r in res]))
    ext = (x0, x0 + nx * cell, y0, y0 + ny * cell)
    letters = "abcdefghij"
    n = len(res)
    fig, axs = plt.subplots(1, n, figsize=(3.7 * n + 0.9, 4.3), squeeze=False)
    xc = x0 + (np.arange(nx) + 0.5) * cell
    yc = y0 + (np.arange(ny) + 0.5) * cell
    XX, YY = np.meshgrid(xc, yc)
    im = None
    for i, (ax, r) in enumerate(zip(axs[0], res)):
        im = ax.imshow(r["d"], origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest")
        if a.arrows:
            s = max(1, int(round(12.0 / cell)))
            sl = (slice(s // 2, None, s), slice(s // 2, None, s))
            ax.quiver(XX[sl], YY[sl], r["dx"][sl] * a.arrow_scale, r["dy"][sl] * a.arrow_scale, angles="xy",
                      scale_units="xy", scale=1, color="w", width=0.006, headwidth=4, headlength=5)
            if i == 0:
                kx, ky = ext[0] + 0.05 * (ext[1] - ext[0]), ext[2] + 0.05 * (ext[3] - ext[2])
                ax.quiver([kx], [ky], [a.arrow_scale], [0], angles="xy", scale_units="xy", scale=1, color="k",
                          width=0.006, headwidth=4, headlength=5)
                ax.text(kx, ky + 0.015 * (ext[3] - ext[2]), f"1 m (drawn ×{a.arrow_scale:g})", ha="left",
                        va="bottom", fontsize=7.5, bbox=dict(fc="w", ec="none", alpha=.8, pad=1))
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"({letters[i]}) {r['name']}", fontsize=11, loc="left")
        st = r["st"]
        txt = (f"{st['mean']:.2f} m" if st["max"] - st["min"] < 0.005 else
               f"mean {st['mean']:.2f} m\n({st['min']:.2f}–{st['max']:.2f})")
        ax.text(ext[1] - 0.02 * (ext[1] - ext[0]), ext[3] - 0.02 * (ext[3] - ext[2]), txt, ha="right", va="top",
                fontsize=9.5, fontweight="bold", bbox=dict(fc="w", ec="none", alpha=.85, pad=2.5))
        bx = ext[0] + 0.05 * (ext[1] - ext[0])
        by = ext[3] - 0.09 * (ext[3] - ext[2])
        ax.plot([bx, bx + 30], [by, by], color="k", lw=3.5, solid_capstyle="butt")
        ax.plot([bx, bx + 30], [by, by], color="w", lw=1.5, solid_capstyle="butt")
        ax.text(bx + 15, by + 0.015 * (ext[3] - ext[2]), "30 m", ha="center", va="bottom", fontsize=8, color="k",
                bbox=dict(fc="w", ec="none", alpha=.8, pad=1.2))
    plt.tight_layout(rect=[0, 0, 0.92, 1])
    cax = fig.add_axes([0.93, 0.16, 0.014, 0.66])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Applied displacement (m)", fontsize=10)
    plt.savefig(a.out, dpi=a.dpi)
    root, ext_ = os.path.splitext(a.out)
    if ext_.lower() != ".pdf":
        plt.savefig(root + ".pdf")
    plt.close(fig)
    print("saved", a.out)


if __name__ == "__main__":
    main()
