"""Figure: NDVI of the fused clouds by vertical layer and height. Reads cache_temporal.npz
written by discussion_analysis.py --only temporal (no cloud is read again).

 fig_vertical_layers: NDVI distribution of the low layer (< 0.2 m) and of the understorey (0.2-2 m)
 fig_vertical_profiles: median NDVI (and interquartile range) vs height, and share of points vs height (structure)
 fig_vertical_density.png: joint density of height and NDVI, one panel per campaign (0-2 m).

python scripts\\figure_vertical.py --cache ...\\results\\discussion_temporal\\cache_temporal.npz --out-dir ...\\results\\figures
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAMPS = ["pre", "post", "recovery"]
LAB = {"pre": "Pre-burn", "post": "Post-burn", "recovery": "Recovery"}
COL = {"pre": "#2a78d6", "post": "#eb6834", "recovery": "#1baf7a"}
NB = np.linspace(-1.0, 1.0, 401)
NB2 = np.linspace(-1.0, 1.0, 201)
GRID = "#dcdbd6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--hmax", type=float, default=1.5); ap.add_argument("--min-pts-hbin", type=int, default=500)
ap.add_argument("--letters", action="store_true", help="add (a), (b), (c) to the panel titles")
a = ap.parse_args()
z = np.load(a.cache)
HB = z["HB"]; hm = 0.5 * (HB[1:] + HB[:-1]); nm = 0.5 * (NB2[1:] + NB2[:-1]); mid = 0.5 * (NB[1:] + NB[:-1])
L = (lambda s: s) if a.letters else (lambda s: s[4:])
os.makedirs(a.out_dir, exist_ok=True)

def prof(k):
    H2 = z[f"{k}|H2"].astype(float); tot = H2.sum(axis=1); good = tot >= a.min_pts_hbin
    c = np.cumsum(H2, axis=1); out = {}
    for n, q in (("p25", .25), ("median", .5), ("p75", .75)):
        idx = np.array([np.searchsorted(c[i], q * tot[i]) if tot[i] > 0 else 0 for i in range(len(tot))])
        out[n] = np.where(good, nm[np.clip(idx, 0, len(nm) - 1)], np.nan)
    return H2, tot, good, out

def finish(fig, axs, name):
    for a_ in axs:
        a_.spines[["top", "right"]].set_visible(False); a_.grid(True, color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, name + ".png"), dpi=300); fig.savefig(os.path.join(a.out_dir, name + ".pdf"))

# Figure 1: NDVI distribution by vertical layer
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for (cn, a_, t) in (("ground", ax[0], "(a) Low layer (< 0.2 m)"), ("understory", ax[1], "(b) Understorey (0.2 to 2 m)")):
    for k in CAMPS:
        h = z[f"{k}|{cn}|h"]
        a_.plot(mid, h / h.sum() / (NB[1] - NB[0]), color=COL[k], label=LAB[k], lw=1.8)
    a_.set_title(L(t), fontsize=12, loc="left"); a_.set_xlabel("NDVI"); a_.set_ylabel("Density"); a_.set_xlim(-0.2, 1.0)
ax[0].legend(frameon=False)
finish(fig, ax, "fig_vertical_layers")

# Figure 2: profiles with height
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for k in CAMPS:
    H2, tot, good, q = prof(k)
    ax[0].fill_between(hm, q["p25"], q["p75"], color=COL[k], alpha=0.18, lw=0)
    ax[0].plot(hm, q["median"], color=COL[k], lw=1.8, label=LAB[k])
    m = hm <= a.hmax
    ax[1].plot(hm[m], 100 * tot[m] / tot.sum(), color=COL[k], lw=1.8, label=LAB[k])
ax[0].set_title(L("(a) Median NDVI (band: interquartile range)"), fontsize=12, loc="left")
ax[1].set_title(L("(b) Share of points per 5 cm interval"), fontsize=12, loc="left")
ax[0].set_ylabel("NDVI"); ax[0].set_ylim(-0.2, 1.0); ax[1].set_ylabel("Share of points (%)")
for a_ in ax:
    a_.set_xlabel("Height above ground (m)"); a_.set_xlim(0, a.hmax)
ax[0].legend(frameon=False, loc="lower right")
finish(fig, ax, "fig_vertical_profiles")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, constrained_layout=True)
for j, k in enumerate(CAMPS):
    H2, tot, good, q = prof(k)
    col = np.where(tot[:, None] > 0, H2 / np.maximum(tot[:, None], 1), np.nan); col[~good, :] = np.nan
    pm = axes[j].pcolormesh(HB, NB2, col.T, cmap="viridis", shading="flat", rasterized=True, vmin=0)
    axes[j].plot(hm, q["median"], color="white", lw=2.8); axes[j].plot(hm, q["median"], color="black", lw=1.3)
    axes[j].set_xlim(0, a.hmax); axes[j].set_ylim(-0.2, 1.0)
    axes[j].set_title(("(" + "abc"[j] + ") " if a.letters else "") + LAB[k], fontsize=13)
    axes[j].set_xlabel("Height above ground (m)")
axes[0].set_ylabel("NDVI")
fig.colorbar(pm, ax=axes, shrink=0.9, label="Share of points within the height interval")
fig.savefig(os.path.join(a.out_dir, "fig_vertical_density.png"), dpi=300); fig.savefig(os.path.join(a.out_dir, "fig_vertical_density.pdf"))
print("saved in", a.out_dir)
