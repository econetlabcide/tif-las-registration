"""Figure: correlation between the original NDVI raster and the point-cloud greenness
G/(R+G+B) as a function of a residual horizontal offset applied to the registered cloud
(non-circular check). One panel per campaign, same colour scale.

python scripts\\figure_offset_surface.py --combos-root ...\\results\\combos --tif-dir ...\\INPUT\\TIF ^
       --out ...\\results\\figures\\fig_offset_surface.png
"""
import argparse, os, sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_combos as rc

CAMP = [("preburn", "1_", "Pre-burn"), ("postburn", "2_", "Post-burn"), ("recovery", "3_", "Recovery")]


def surface(las, ref, tr, n, radius, step):
    x, y, gr = rc.las_sample(las, n)
    offs = np.round(np.arange(-radius, radius + 1e-9, step), 6)
    z = np.full((len(offs), len(offs)), np.nan)
    for i, oy in enumerate(offs):
        for j, ox in enumerate(offs):
            z[i, j] = rc.pearson(rc.sample_raster(ref, tr, x, y, ox, oy), gr)
    return offs, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos-root", required=True)
    ap.add_argument("--tif-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", default="ndvi_orig")
    ap.add_argument("--n", type=int, default=150_000)
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--letters", action="store_true")
    ap.add_argument("--style", choices=["map", "profile"], default="profile")
    a = ap.parse_args()

    res = {}
    cache = os.path.splitext(a.out)[0] + "_data.npz"
    if os.path.isfile(cache):
        d = np.load(cache)
        res = {k: (d[k + "_offs"], d[k]) for k in (c[0] for c in CAMP)}
    else:
        save = {}
        for folder, pref, _ in CAMP:
            tif = [f for f in glob.glob(os.path.join(a.tif_dir, pref + "*ndvi*.tif"))][0]
            ref, tr = rc.load_ref(tif)
            las = os.path.join(a.combos_root, folder, a.layer, "fusion.las")
            print(f"{folder}: {os.path.basename(tif)} ...", flush=True)
            offs, z = surface(las, ref, tr, a.n, a.radius, a.step)
            res[folder] = (offs, z)
            save[folder], save[folder + "_offs"] = z, offs
        np.savez(cache, **save)

    if a.style == "profile":
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True, constrained_layout=True)
        for i, (ax, (folder, _, name)) in enumerate(zip(axes, CAMP)):
            offs, z = res[folder]
            k = np.nanargmax(z); iy, ix = np.unravel_index(k, z.shape)
            i0 = int(np.argmin(abs(offs)))
            ax.axvspan(-0.05, 0.05, color="0.9", zorder=0)
            ax.axvline(0, color="0.4", lw=0.8, ls="--", zorder=1)
            ax.plot(offs, z[iy, :], "o-", color="#1f77b4", ms=4, label="Along X (through the maximum)")
            ax.plot(offs, z[:, ix], "s-", color="#d62728", ms=4, label="Along Y (through the maximum)")
            ax.annotate(f"r = {z[i0, i0]:.3f} at (0, 0)\nmaximum r = {np.nanmax(z):.3f}",
                        xy=(0.97, 0.97), xycoords="axes fraction", fontsize=9, va="top", ha="right")
            ax.set_xlabel("Offset applied to the registered cloud (m)")
            if i == 0:
                ax.set_ylabel("Pearson correlation (NDVI vs. G/(R+G+B))")
            ax.set_title(("abc"[i] + ") " if a.letters else "") + name, fontsize=13)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(loc="lower left", fontsize=9, frameon=False)
        out = os.path.splitext(a.out)[0] + "_profiles.png"
        fig.savefig(out, dpi=300); fig.savefig(os.path.splitext(out)[0] + ".pdf")
        print("saved", out)
        return

    vmin = np.nanmin([np.nanmin(z) for _, z in res.values()])
    vmax = np.nanmax([np.nanmax(z) for _, z in res.values()])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), constrained_layout=True)
    for i, (ax, (folder, _, name)) in enumerate(zip(axes, CAMP)):
        offs, z = res[folder]
        h = (offs[1] - offs[0]) / 2
        im = ax.imshow(z, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax,
                       extent=[offs[0] - h, offs[-1] + h, offs[0] - h, offs[-1] + h])
        k = np.nanargmax(z); iy, ix = np.unravel_index(k, z.shape)
        ax.plot(0, 0, "+", color="white", ms=12, mew=1.5, label="Registered position (0, 0)")
        ax.plot(offs[ix], offs[iy], "o", mfc="none", mec="red", ms=11, mew=1.5,
                label=f"Maximum ({offs[ix]:+.1f}, {offs[iy]:+.1f}) m")
        ax.set_xlabel("Offset in X (m)")
        if i == 0:
            ax.set_ylabel("Offset in Y (m)")
        ax.set_title(("abc"[i] + ") " if a.letters else "") + name, fontsize=13)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
        print(f"{name}: r at (0,0) = {z[np.argmin(abs(offs)), np.argmin(abs(offs))]:.4f}, max {np.nanmax(z):.4f} at ({offs[ix]:+.1f}, {offs[iy]:+.1f}) m")
    fig.colorbar(im, ax=axes, shrink=0.85, label="Pearson correlation (NDVI vs. G/(R+G+B))")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=300)
    fig.savefig(os.path.splitext(a.out)[0] + ".pdf")
    print("saved", a.out)


if __name__ == "__main__":
    main()
