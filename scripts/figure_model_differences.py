#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure from cache_models.npz (written by discussion_analysis.py --only models).
Cumulative share of points whose position (top) or assigned NDVI (bottom) differs from the selected model by
at most x. One column per campaign, same axes in the three columns. Only numpy and matplotlib are needed.
Usage: python scripts\\figure_model_differences.py [--root ..\\results\\discussion_models] [--letters]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAMPS = ["pre", "post", "recovery"]
TITLE = {"pre": "Pre-burn", "post": "Post-burn", "recovery": "Recovery"}
MODELS = ["Translation", "Rigid", "Similarity", "Affine", "CPD (non-rigid)"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdbd6"
DX = np.linspace(0, 3.0, 1501)
DN = np.linspace(0, 2.0, 401)
XMAX_DX = {"pre": 1.2, "post": 0.8, "recovery": 0.2}   # horizontal axis zoomed per campaign (see caption)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("..", "results", "discussion_models"))
    ap.add_argument("--letters", action="store_true", help="add a), b), c) to the panel titles")
    ap.add_argument("--grid", type=float, default=0.09, help="fine grid size shown as a reference line (m)")
    a = ap.parse_args()
    z = np.load(os.path.join(a.root, "cache_models.npz"))
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "savefig.dpi": 300, "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.8})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    for j, k in enumerate(CAMPS):
        sel = next((m for m in MODELS if f"{k}|{m}|id" in z.files and bool(z[f"{k}|{m}|id"])), "n/a")
        for i, (edges, key, xmax, xl) in enumerate([(DX, "hx", XMAX_DX[k], "Horizontal displacement between models (m)"),
                                                    (DN, "hn", 0.8, "Absolute NDVI difference")]):
            ax = axes[i, j]
            for mi, m in enumerate(MODELS):
                kk = f"{k}|{m}|{key}"
                if kk not in z.files or bool(z[f"{k}|{m}|id"]):
                    continue
                h = z[kk].astype(float)
                cdf = np.concatenate([[0.0], np.cumsum(h) / max(h.sum(), 1)])
                ax.step(edges, cdf, where="post", color=CAT[mi], label=m)
            if i == 0:
                ax.axvline(a.grid, color=INK2, ls="--", lw=1)
            ax.set_xlim(0, xmax)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel(xl)
            if j == 0:
                ax.set_ylabel("Share of points with a difference\nup to this value")
            if i == 0:
                t = (f"({'abc'[j]}) " if a.letters else "") + TITLE[k]
                if sel != "n/a":
                    t += f"\nselected model: {sel}"
                ax.set_title(t, loc="left", fontsize=12, fontweight="bold")
    h, l = axes[0, 0].get_legend_handles_labels()
    # legend entries come from the first column that has every model but the selected one: build from all
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], color=c, lw=2) for c in CAT] + [Line2D([0], [0], color=INK2, lw=1, ls="--")],
               MODELS + [f"Fine grid ({a.grid} m)"], loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, -0.01), fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.root, f"fig_model_differences_cdf.{ext}"), bbox_inches="tight", facecolor="white")
    print("figure:", os.path.join(a.root, "fig_model_differences_cdf.png"))


if __name__ == "__main__":
    main()
