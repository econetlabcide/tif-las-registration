#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Map of the residual shift per cell (spatial consistency criterion of the quality control): the three campaigns in ONE
figure, each panel labelled with its campaign, with a scale bar and the SAME crop (the area common to the three clouds).
Each cell with enough correspondences is coloured by the magnitude of its residual shift after the final model
(qc_cell_consistency.csv written by the pipeline). The NDVI orthomosaic is used as background (the .npz files written by
figure_correspondences.py capture). No pipeline run is needed.

Usage (from the repository root):
  python scripts/figure_qc_cells.py --models-root <results/models> --corr-dir <results/figures> \
      --cell-m 15 30 15 --out <results/figures/fig_qc_cells.png>
(needs <corr-dir>/fig_correspondences_footprint.npy, created by `figure_correspondences.py plot`)
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_correspondences as fc  # noqa: E402


def read_cells(path, cell_m):
    with open(path, encoding="utf-8") as f:
        r = list(csv.DictReader(f))
    col = np.array([int(x["cell_col"]) for x in r])
    row = np.array([int(x["cell_row"]) for x in r])
    mag = np.hypot([float(x["resid_dx"]) for x in r], [float(x["resid_dy"]) for x in r])
    return col * cell_m, row * cell_m, mag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-root", required=True, help="Folder with preburn/, postburn/, recovery/ (qc_cell_consistency.csv)")
    ap.add_argument("--corr-dir", required=True, help="Folder with corr_*.npz and fig_correspondences_footprint.npy")
    ap.add_argument("--cell-m", type=float, nargs=3, default=[15, 30, 15], help="Cell size (m): pre, post, recov")
    ap.add_argument("--vmax", type=float, default=0.2, help="Upper limit of the colour scale (m)")
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--scale-m", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon, Rectangle
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})

    poly = np.load(os.path.join(a.corr_dir, "fig_correspondences_footprint.npy"))
    ext = (poly[:, 0].min() - a.margin, poly[:, 0].max() + a.margin,
           poly[:, 1].min() - a.margin, poly[:, 1].max() + a.margin)
    camps = [("preburn", "Pre-burn"), ("postburn", "Post-burn"), ("recovery", "Recovery")]
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(0, a.vmax)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)
    for k, (ax, (folder, label)) in enumerate(zip(axes, camps)):
        z = np.load(os.path.join(a.corr_dir, f"corr_{folder}.npz"), allow_pickle=False)
        t = z["transform"]
        nrow, ncol = z["ndvi"].shape
        left, top = t[2], t[5]
        right, bottom = left + t[0] * ncol, top + t[4] * nrow
        bg = np.where(z["valid"], z["ndvi"], np.nan)
        im = ax.imshow(bg, cmap="gray", vmin=-0.2, vmax=1.0, extent=(left, right, bottom, top), interpolation="nearest")
        clip = MplPolygon(poly, closed=True, transform=ax.transData)
        im.set_clip_path(clip)
        cs = a.cell_m[k]
        x0, y0, mag = read_cells(os.path.join(a.models_root, folder, "qc_cell_consistency.csv"), cs)
        for x, y, m in zip(x0, y0, mag):
            r = Rectangle((x, y), cs, cs, facecolor=cmap(norm(min(m, a.vmax))), edgecolor="white", lw=0.8, alpha=0.9, zorder=3)
            ax.add_patch(r)
            r.set_clip_path(MplPolygon(poly, closed=True, transform=ax.transData))
        ax.add_patch(MplPolygon(poly, closed=True, fill=False, ec="black", lw=1.0, zorder=4))
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"({'abc'[k]}) {label}", fontsize=13)
        fc.scale_bar(ax, ext, a.scale_m)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, shrink=0.8, pad=0.01, aspect=30)
    cb.set_label("Residual shift of the cell after the final model (m)")
    fig.savefig(a.out, dpi=300)
    print("Figure saved in", a.out)


if __name__ == "__main__":
    main()
