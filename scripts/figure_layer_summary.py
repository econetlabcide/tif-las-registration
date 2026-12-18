#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Two figures: effect of the registration layer in the three campaigns (fig_layer_displacement, fig_layer_offset).

Columns (a, b, c) = pre-burn, post-burn and recovery. Same layers, same order, same horizontal scale in every column.
  Top row    : horizontal displacement of the points of the cloud with respect to the registration made with the NDVI
               raster (marker = mean, line = P95), from layer_sensitivity_displacement.csv.
  Bottom row : residual offset of the fused cloud, estimated independently of the registration,
               from resumen_<campaign>.csv (columns fus_off_m).
Layers whose registration did not meet the quality criteria (or ended without correspondences) are drawn in grey.
Dashed line = size of the fine grid (0.09 m).

Usage (cmd, from the repo folder):
  python scripts\\figure_layer_summary.py
Defaults: --combos ..\\results\\combos  --disp ..\\results\\layer_sensitivity\\layer_sensitivity_displacement.csv
          --out ..\\results\\figures
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CAMPS = [("preburn", "Pre-burn"), ("postburn", "Post-burn"), ("recovery", "Recovery")]
LAYERS = [  # (key in the files, label)
    ("ndvi_orig", "NDVI (reference)"), ("ndvi", "NDVI (rebuilt)"), ("gndvi", "GNDVI"), ("ndre", "NDRE"),
    ("rendvi", "RENDVI"), ("ngrdi", "NGRDI"), ("rgb_greenness", "RGB greenness"), ("exg", "ExG"), ("gli", "GLI"),
    ("pca1", "PC1"), ("blend_ndvi_rgb", "Blend NDVI + RGB"), ("blend_ndvi_ndre", "Blend NDVI + NDRE"),
    ("blend_4idx", "Blend of four indices"),
]
GRID = 0.09
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})
OK, BAD = "#1f5fa8", "#9a9a9a"


def num(s):
    try:
        return float(str(s).replace(",", "."))
    except ValueError:
        return float("nan")


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", default=os.path.join("..", "results", "combos"))
    ap.add_argument("--disp", default=os.path.join("..", "results", "layer_sensitivity",
                                                   "layer_sensitivity_displacement.csv"))
    ap.add_argument("--out", default=os.path.join("..", "results", "figures"))
    ap.add_argument("--xmax", type=float, default=0.72, help="upper limit of the horizontal axis (m)")
    ap.add_argument("--letters", action="store_true", help="add the letters (a), (b), (c) to the column titles")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    disp = {(r["campaign"], r["layer"]): r for r in read(a.disp)}
    ys = list(range(len(LAYERS)))[::-1]
    res_all = {camp: {r["name"]: r for r in read(os.path.join(a.combos, camp, f"resumen_{camp}.csv"))}
               for camp, _ in CAMPS}
    specs = [("displacement", "Displacement relative to the NDVI registration (m)", "fig_layer_displacement"),
             ("offset", "Residual offset of the fused cloud (m)", "fig_layer_offset")]

    for kind, xlabel, fname in specs:
        fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.1), sharex=True, sharey=True)
        for j, (camp, title) in enumerate(CAMPS):
            ax = axs[j]
            res = res_all[camp]
            for (key, lab), y in zip(LAYERS, ys):
                r = res.get(key, {})
                passed = r.get("qc", "").strip().upper() == "YES"
                ref = key == "ndvi_orig"
                if not passed:
                    ax.text(a.xmax * 0.17, y, "QC not met", color=BAD, va="center", fontsize=7.5, style="italic")
                    continue
                if kind == "displacement":
                    if ref:
                        m = p95 = 0.0
                    else:
                        d = disp.get((camp, key))
                        if d is None:
                            continue
                        m, p95 = num(d["disp_mean_m"]), num(d["disp_p95_m"])
                    if not ref:
                        ax.plot([0, p95], [y, y], color=OK, lw=1.4, zorder=2)
                else:
                    m = num(r.get("fus_off_m", "nan"))
                    if m != m:
                        continue
                    ax.plot([0, m], [y, y], color=OK, lw=1.4, zorder=2)
                ax.plot(m, y, "D" if ref else "o", color="black" if ref else OK, ms=5 if ref else 6, zorder=3)
            ax.axvline(GRID, color="0.4", ls="--", lw=0.9, zorder=1)
            ax.grid(axis="y", color="0.9", lw=0.6, zorder=0)
            ax.set_ylim(-0.7, len(LAYERS) - 0.3)
            ax.set_xlim(-0.01 * a.xmax / 0.72, a.xmax)
            ax.set_title(("(" + "abc"[j] + ") " if a.letters else "") + title, fontsize=11)
            ax.set_xlabel(xlabel, fontsize=9)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axs[0].set_yticks(ys)
        axs[0].set_yticklabels([lab for _, lab in LAYERS], fontsize=8.5)
        if kind == "displacement":
            hs = [Line2D([0], [0], marker="o", color=OK, lw=1.4, ms=6, label="Mean (circle) and 95th percentile (line end)")]
        else:
            hs = [Line2D([0], [0], marker="o", color=OK, lw=1.4, ms=6, label="Residual offset")]
        hs += [Line2D([0], [0], marker="D", color="black", lw=0, ms=5, label="Reference registration (NDVI)"),
               Line2D([0], [0], color="0.4", ls="--", lw=0.9, label=f"Fine grid ({GRID} m)"),
               Line2D([0], [0], color="none", label="QC not met: no result")]
        hs[-1].set_label("grey text: QC not met")
        fig.legend(handles=hs[:-1], loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(a.out, f"{fname}.{ext}"), dpi=300 if ext == "png" else None)
        plt.close(fig)
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
