"""Combined model-comparison figure (RMSE and P95 of the four candidate models,
one panel per campaign), read from the pipeline logs. No pipeline re-run needed.

python scripts\\figure_models.py --combos-root ...\\results\\combos --out ...\\results\\figures\\fig_models.png
"""
import argparse, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

LABEL = {"traslacion": "Translation", "rigido": "Rigid", "similitud": "Similarity", "afin": "Affine"}
CAMP = [("preburn", "Pre-burn"), ("postburn", "Post-burn"), ("recovery", "Recovery")]
ROW = re.compile(r"^\s+(traslacion|rigido|similitud|afin)\s+\d+\s+(?:-?[\d.]+\s+){4}([\d.]+)\s+([\d.]+)\s*$")
SEL = re.compile(r"Selected model \(rigid/affine\):\s+(\w+)")


def parse(path):
    rows, chosen = {}, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            m = ROW.match(ln)
            if m and m.group(1) not in rows:
                rows[m.group(1)] = (float(m.group(2)), float(m.group(3)))
            m = SEL.search(ln)
            if m and chosen is None:
                chosen = m.group(1)
    return rows, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos-root", required=True)
    ap.add_argument("--layer", default="ndvi_orig")
    ap.add_argument("--out", required=True)
    ap.add_argument("--letters", action="store_true", help="add a), b), c) to the panel titles")
    a = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    gmax = 0.0
    for i, (ax, (folder, name)) in enumerate(zip(axes, CAMP)):
        rows, chosen = parse(os.path.join(a.combos_root, folder, a.layer, "log.txt"))
        if len(rows) != 4:
            raise SystemExit(f"{folder}: found {len(rows)} model rows in log.txt")
        keys = ["traslacion", "rigido", "similitud", "afin"]
        rmse = [rows[k][0] for k in keys]
        p95 = [rows[k][1] for k in keys]
        x = np.arange(4); w = 0.38
        c1 = ["#2ca02c" if k == chosen else "#1f77b4" for k in keys]
        c2 = ["#98df8a" if k == chosen else "#aec7e8" for k in keys]
        b1 = ax.bar(x - w/2, rmse, w, color=c1)
        b2 = ax.bar(x + w/2, p95, w, color=c2)
        top = max(p95)
        gmax = max(gmax, top)
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.012, f"{b.get_height():.3f}",
                        ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels([LABEL[k] for k in keys])
        if i == 0:
            ax.set_ylabel("Validation error (m)")
        prefix = "abc"[i] + ") " if a.letters else ""
        ax.set_title(f"{prefix}{name}", fontsize=13)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, gmax*1.1)
    fig.legend(handles=[Patch(color="#1f77b4", label="RMSE"), Patch(color="#aec7e8", label="P95"),
                            Patch(color="#2ca02c", label="Selected model")], loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=300)
    fig.savefig(os.path.splitext(a.out)[0] + ".pdf")
    print("saved", a.out)


if __name__ == "__main__":
    main()
