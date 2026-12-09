"""Figure: mean NDVI by height class and campaign with the NDVI reference and with every alternative
registration layer that met the quality criteria. Reads layer_sensitivity_ndvi_by_height_class.csv.

python scripts\\figure_layer_ndvi.py --csv ...\\results\\layer_sensitivity\\layer_sensitivity_ndvi_by_height_class.csv --out ...\\results\\figures\\fig_layer_ndvi.png
"""
import argparse, csv, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAMP = [("preburn", "Pre-burn", "#2a78d6"), ("postburn", "Post-burn", "#eb6834"), ("recovery", "Recovery", "#1baf7a")]
CLS = [("ground", "Ground\n(< 0.2 m)"), ("understory", "Understory\n(0.2–2 m)"), ("above", "Above\n(≥ 2 m)")]

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig"), delimiter=";"))
ref = {}; cand = collections.defaultdict(list)
for r in rows:
    k = (r["campaign"], r["height_class"])
    ref[k] = float(r["mean_ndvi_reference"])
    cand[k].append(float(r["mean_ndvi_candidate"]))

fig, ax = plt.subplots(figsize=(9, 5.2))
w = 0.26
for ci, (c, name, col) in enumerate(CAMP):
    for xi, (h, _) in enumerate(CLS):
        x = xi + (ci - 1) * w
        v = np.array(cand[(c, h)] + [ref[(c, h)]])
        ax.plot([x, x], [v.min(), v.max()], color=col, lw=6, alpha=0.35, solid_capstyle="round")
        ax.scatter([x] * len(cand[(c, h)]), cand[(c, h)], s=10, color=col, alpha=0.6, zorder=3)
        ax.scatter([x], [ref[(c, h)]], s=70, marker="D", color=col, edgecolor="black", lw=0.8, zorder=4)
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in CLS])
ax.set_ylabel("Mean NDVI"); ax.set_ylim(0, 0.9)
ax.spines[["top", "right"]].set_visible(False)
h = [plt.Line2D([], [], marker="s", ls="", color=col, label=n) for _, n, col in CAMP]
h += [plt.Line2D([], [], marker="D", ls="", mfc="white", mec="black", label="NDVI orthomosaic (reference)"),
      plt.Line2D([], [], marker="o", ls="", ms=4, color="0.4", label="Alternative layers meeting the criteria")]
ax.legend(handles=h, loc="upper left", fontsize=9, frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(a.out, dpi=300); fig.savefig(a.out.rsplit(".", 1)[0] + ".pdf")
print("saved", a.out)
