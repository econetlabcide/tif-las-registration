#!/usr/bin/env python3
"""Sensitivity of vegetation indices to the burn and saturation in the pre-burn campaign.

For each index computed from the multispectral bands of the orthomosaics, the script
measures, within the area covered by the point clouds of the three campaigns:

  * burn sensitivity: change of the index between the pre-burn and post-burn campaigns,
    expressed as a standardised effect size (Cohen's d, with the pooled standard deviation)
    and as the probability that a random pre-burn pixel has a higher value than a random
    post-burn pixel (AUC, 0.5 = no separation, 1 = complete separation). The share of the
    loss regained in the recovery campaign is also reported.
  * saturation in the pre-burn campaign: share of pixels above fixed values (only for the
    normalised-difference indices, bounded in [-1, 1]) and the compression of the upper
    tail, (P99 - P95) / (P95 - P50), which is small when the values pile up near a ceiling.

The area is the one occupied by all three point clouds, computed on a grid of
--cell metres from the LAS files (or the polygon given with --polygon-xy). The orthomosaic
pixels are read without resampling, so each campaign keeps its own grid.

Outputs (in --out-dir): index_sensitivity_stats.csv (one row per index and campaign),
index_sensitivity_effect.csv (one row per index) and figure_index_sensitivity.png/.pdf.

Example:
  python scripts/index_sensitivity.py --tif-dir INPUT/TIF \\
      --las-pre INPUT/PRE.las --las-post INPUT/POST.las --las-recov INPUT/RECOV.las \\
      --out-dir results/index_sensitivity
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

CAMPS = {"preburn": "1_", "postburn": "2_", "recovery": "3_"}
ORDER = ["preburn", "postburn", "recovery"]
ATTRS = ["ndvi", "blue", "green", "red", "rededge", "nir"]
EPS = 1e-9
# Indices that depend only on the pixel itself (no scene-wide standardisation), so that
# their values are comparable between campaigns.
INDICES = ["ndvi", "gndvi", "ndre", "rendvi", "ngrdi", "rgb_greenness", "exg", "gli"]
BOUNDED = ["ndvi", "gndvi", "ndre", "rendvi", "ngrdi"]
LABELS = {"ndvi": "NDVI", "gndvi": "GNDVI", "ndre": "NDRE", "rendvi": "RENDVI",
          "ngrdi": "NGRDI", "rgb_greenness": "RGB greenness", "exg": "ExG", "gli": "GLI"}


# ------------------------------------------------------------------ statistics --
def effect_size(a, b, max_n=1_000_000, seed=0):
    """Cohen's d of a - b (pooled SD) and AUC = P(a > b) + 0.5 P(a == b)."""
    rng = np.random.default_rng(seed)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size > max_n:
        a = rng.choice(a, max_n, replace=False)
    if b.size > max_n:
        b = rng.choice(b, max_n, replace=False)
    sd = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
    d = (a.mean() - b.mean()) / sd if sd > 0 else np.nan
    bs = np.sort(b)
    lo = np.searchsorted(bs, a, side="left")
    hi = np.searchsorted(bs, a, side="right")
    auc = float(((lo + hi) / 2.0).mean() / b.size)
    return float(d), auc


def describe(x):
    x = x[np.isfinite(x)]
    p5, p50, p95, p99 = np.percentile(x, [5, 50, 95, 99])
    tail = (p99 - p95) / (p95 - p50) if p95 > p50 else np.nan
    return dict(n=int(x.size), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                p5=float(p5), p50=float(p50), p95=float(p95), p99=float(p99),
                tail_compression=float(tail),
                share_ge_0p8=float((x >= 0.8).mean()), share_ge_0p9=float((x >= 0.9).mean()))


# --------------------------------------------------------------------- indices --
def nd(a, b):
    s = a + b
    out = (a - b) / np.where(np.abs(s) > EPS, s, np.nan)
    return out


def build_indices(B, G, R, RE, N, ndvi):
    """Indices that do not depend on scene-wide standardisation."""
    with np.errstate(all="ignore"):
        s = R + G + B
        ok = np.abs(s) > EPS
        g_ch = np.where(ok, G / np.where(ok, s, 1), np.nan)
        r_ch = np.where(ok, R / np.where(ok, s, 1), np.nan)
        b_ch = np.where(ok, B / np.where(ok, s, 1), np.nan)
        return {
            "ndvi": ndvi,
            "gndvi": nd(N, G),
            "ndre": nd(N, RE),
            "rendvi": nd(RE, R),
            "ngrdi": nd(G, R),
            "rgb_greenness": g_ch,
            "exg": 2 * g_ch - r_ch - b_ch,
            "gli": (2 * G - R - B) / (2 * G + R + B),
        }


# ------------------------------------------------------------------ footprint --
class Footprint:
    """Boolean grid of cells (cell metres) occupied by all the clouds."""

    def __init__(self, x0, y0, cell, grid):
        self.x0, self.y0, self.cell, self.grid = x0, y0, cell, grid

    @property
    def bounds(self):
        ny, nx = self.grid.shape
        return (self.x0, self.y0, self.x0 + nx * self.cell, self.y0 + ny * self.cell)

    @property
    def area(self):
        return float(self.grid.sum() * self.cell ** 2)

    def contains(self, x, y):
        ix = np.floor((x - self.x0) / self.cell).astype(np.int64)
        iy = np.floor((y - self.y0) / self.cell).astype(np.int64)
        ny, nx = self.grid.shape
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        out = np.zeros(x.shape, dtype=bool)
        out[ok] = self.grid[iy[ok], ix[ok]]
        return out


def occupied_cells_las(path, cell, chunk=5_000_000):
    import laspy
    cells = set()
    with laspy.open(path) as f:
        for pts in f.chunk_iterator(chunk):
            ix = np.floor(np.asarray(pts.x) / cell).astype(np.int64)
            iy = np.floor(np.asarray(pts.y) / cell).astype(np.int64)
            cells.update(np.unique(ix * 100_000_000 + iy).tolist())
    return cells


def footprint_from_las(paths, cell):
    common = None
    for p in paths:
        print(f"  reading {os.path.basename(p)}", flush=True)
        c = occupied_cells_las(p, cell)
        common = c if common is None else common & c
    arr = np.array(sorted(common), dtype=np.int64)
    ix, iy = arr // 100_000_000, arr % 100_000_000
    x0, y0 = ix.min(), iy.min()
    grid = np.zeros((iy.max() - y0 + 1, ix.max() - x0 + 1), dtype=bool)
    grid[iy - y0, ix - x0] = True
    return Footprint(x0 * cell, y0 * cell, cell, grid)


def footprint_from_polygon(path, cell):
    from matplotlib.path import Path
    poly = np.loadtxt(path)
    x0, y0 = np.floor(poly.min(axis=0) / cell) * cell
    x1, y1 = np.ceil(poly.max(axis=0) / cell) * cell
    xs = x0 + (np.arange(int((x1 - x0) / cell)) + 0.5) * cell
    ys = y0 + (np.arange(int((y1 - y0) / cell)) + 0.5) * cell
    X, Y = np.meshgrid(xs, ys)
    inside = Path(poly).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
    return Footprint(x0, y0, cell, inside)


# --------------------------------------------------------------------- rasters --
def find_bands(tif_dir, prefix):
    out = {}
    for p in glob.glob(os.path.join(tif_dir, prefix + "*.tif")):
        n = os.path.basename(p).lower().replace("_", " ")
        if "ndvi" in n:
            k = "ndvi"
        elif "red edge" in n or "rededge" in n:
            k = "rededge"
        elif "blue" in n:
            k = "blue"
        elif "green" in n:
            k = "green"
        elif "nir" in n:
            k = "nir"
        elif "red" in n:
            k = "red"
        else:
            continue
        out[k] = p
    missing = [k for k in ATTRS if k not in out]
    if missing:
        sys.exit(f"ERROR: bands not found for prefix {prefix} in {tif_dir}: {missing}")
    return out


def read_campaign(paths, fp):
    """Reads the bands of a campaign inside the footprint. Returns dict of 1D arrays."""
    import rasterio
    from rasterio.windows import from_bounds
    arrs, valid = {}, None
    transform, win = None, None
    for k in ATTRS:
        with rasterio.open(paths[k]) as src:
            if win is None:
                win = from_bounds(*fp.bounds, transform=src.transform)
                win = win.round_offsets().round_lengths()
                transform = src.window_transform(win)
            a = src.read(1, window=win, boundless=True, fill_value=np.nan).astype(np.float32)
            ok = np.isfinite(a)
            if src.nodata is not None:
                ok &= a != np.float32(src.nodata)
        arrs[k] = a
        valid = ok if valid is None else valid & ok
    rows, cols = np.indices(valid.shape)
    xs, ys = transform * (cols + 0.5, rows + 0.5)
    inside = fp.contains(np.asarray(xs), np.asarray(ys))
    allzero = np.ones(valid.shape, dtype=bool)
    for k in ATTRS:
        allzero &= arrs[k] == 0
    keep = valid & inside & ~allzero
    idx = build_indices(arrs["blue"], arrs["green"], arrs["red"], arrs["rededge"],
                        arrs["nir"], arrs["ndvi"])
    return {k: v[keep].astype(np.float32) for k, v in idx.items()}, int(keep.sum())


# ---------------------------------------------------------------------- output --
def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        w.writerows(rows)


def make_figure(eff, hists, out_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    names = sorted(eff, key=lambda k: -eff[k]["d"])
    ax = axs[0]
    ax.barh([LABELS[k] for k in names][::-1], [eff[k]["d"] for k in names][::-1], color="#1b7837")
    ax.set_xlabel("Cohen's d (pre-burn minus post-burn)")
    ax.set_title("(a) Sensitivity to the burn", fontsize=10, loc="left")
    ax.grid(axis="x", alpha=0.3)
    ax = axs[1]
    for k in ("ndvi", "gndvi", "ndre", "rendvi"):
        if k in hists:
            edges, h = hists[k]
            ax.plot(0.5 * (edges[1:] + edges[:-1]), h, lw=1.8, label=LABELS[k])
    ax.set_xlim(-0.2, 1.0)
    ax.set_xlabel("Index value in the pre-burn campaign")
    ax.set_ylabel("Share of pixels per 0.01")
    ax.set_title("(b) Pre-burn distribution", fontsize=10, loc="left")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{out_base}.{ext}", dpi=300)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tif-dir", required=True, help="Folder with the band GeoTIFFs of the campaigns")
    ap.add_argument("--las-pre")
    ap.add_argument("--las-post")
    ap.add_argument("--las-recov")
    ap.add_argument("--polygon-xy", help="Text file with x y per row: area of analysis (instead of the LAS files)")
    ap.add_argument("--cell", type=float, default=1.0, help="Cell size of the footprint (m)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    if a.polygon_xy:
        fp = footprint_from_polygon(a.polygon_xy, a.cell)
    elif a.las_pre and a.las_post and a.las_recov:
        fp = footprint_from_las([a.las_pre, a.las_post, a.las_recov], a.cell)
    else:
        sys.exit("ERROR: give --polygon-xy or the three LAS files")
    print(f"Area of analysis: {fp.area / 1e4:.3f} ha", flush=True)

    data, rows = {}, []
    for camp in ORDER:
        print(f"[{camp}] reading bands", flush=True)
        data[camp], n = read_campaign(find_bands(a.tif_dir, CAMPS[camp]), fp)
        print(f"  {n:,} pixels", flush=True)
        for k in INDICES:
            s = describe(data[camp][k])
            rows.append([camp, k] + [s[c] for c in ("n", "mean", "sd", "p5", "p50", "p95", "p99",
                                                    "tail_compression", "share_ge_0p8", "share_ge_0p9")])
    write_csv(os.path.join(a.out_dir, "index_sensitivity_stats.csv"),
              ["campaign", "index", "n", "mean", "sd", "p5", "p50", "p95", "p99",
               "tail_compression", "share_ge_0p8", "share_ge_0p9"], rows)

    eff, erows = {}, []
    for k in INDICES:
        d, auc = effect_size(data["preburn"][k], data["postburn"][k])
        m = {c: float(np.nanmean(data[c][k])) for c in ORDER}
        loss = m["preburn"] - m["postburn"]
        regained = (m["recovery"] - m["postburn"]) / loss if abs(loss) > EPS else np.nan
        eff[k] = dict(d=d, auc=auc)
        erows.append([k, d, auc, regained])
    write_csv(os.path.join(a.out_dir, "index_sensitivity_effect.csv"),
              ["index", "cohens_d_pre_post", "auc_pre_gt_post", "share_of_loss_regained_in_recovery"], erows)

    hists = {}
    for k in ("ndvi", "gndvi", "ndre", "rendvi"):
        x = data["preburn"][k]
        x = x[np.isfinite(x)]
        h, edges = np.histogram(x, bins=np.arange(-0.2, 1.0001, 0.01))
        hists[k] = (edges, h / x.size)
    make_figure(eff, hists, os.path.join(a.out_dir, "figure_index_sensitivity"))
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
