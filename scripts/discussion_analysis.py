# -*- coding: utf-8 -*-
"""
discussion_analysis.py  --  Quantitative analyses for the paper's Discussion.

Reads the FINAL FUSED clouds (fields x, y, z and NDVI = 'raster_value') of the three campaigns and produces
figures (English text, PNG 300 dpi + PDF) and CSV files (separator ';', comma as decimal mark).

Analyses:
  models    Histograms of differences between models. For each campaign it compares the LAS of the
            selected model (<pre|post|recovery>burn_final.las) with the LAS of each candidate model
            (__modelo_traslacion/rigido/similitud/afin/cpd_no_rigido):
              - horizontal displacement between models at each point (m)
              - |difference in assigned NDVI| at each point
  temporal  Normalises heights (simple DTM = minimum per cell), classifies each point as ground /
            understory / above according to its height above ground, and computes mean, median, mode, min, max,
            P5 and P95 of the NDVI per class and epoch (only within the footprint common to the three clouds).
  height    NDVI-height relationship (2D histogram and median/IQR per height bin) per epoch.
            (temporal and height are computed together with "--only temporal"; "--only models" does only
            the model histograms; without --only everything is done.)

Usage (from any folder):
  python discussion_analysis.py --dry-run
  python discussion_analysis.py
  python discussion_analysis.py --only models
  python discussion_analysis.py --replot            (redraws figures from the caches)
  python discussion_analysis.py --only temporal --ground-max 0.2 --under-max 2.0

The clouds are read in chunks: there is no need to hold all 70 million points in RAM.
If a file is not found, pass its explicit path (--las-pre, --las-post, --las-recovery).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DEFAULT = "."   # formerly a local absolute path; use --root to give the results folder
OUT_DEFAULT = "discussion_analysis"

CAMPS = ["pre", "post", "recovery"]
CAMP_LABEL = {"pre": "Pre-burn", "post": "Post-burn", "recovery": "Recovery"}
# candidate models: (file suffix, label in the figure)
MODELS = [("traslacion", "Translation"), ("rigido", "Rigid"), ("similitud", "Similarity"),
          ("afin", "Affine"), ("cpd_no_rigido", "CPD (non-rigid)")]

NDVI_DIM = "raster_value"
CHUNK = 2_000_000

# Fixed categorical palette (fixed order, one colour per entity): blue, orange, aqua, yellow, magenta
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
EPOCH_COLOR = {"pre": CAT[0], "post": CAT[1], "recovery": CAT[2]}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdbd6"


# ----------------------------------------------------------------------------------------------
# figure style
def style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "font.size": 9,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "lines.linewidth": 1.5,
    })


def save_fig(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  figure: {os.path.join(out_dir, name)}.png/.pdf", flush=True)


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{v:.4f}".replace(".", ",")
    return str(v)


def write_csv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in cols])
    print(f"  csv: {path}", flush=True)


# ----------------------------------------------------------------------------------------------
# file discovery
def discover(root):
    """found[camp] = {'selected': path, 'models': {suffix: path}} (the most recent one if there are duplicates)."""
    best = {}
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            low = f.lower()
            if not low.endswith(".las") or "final" not in low:
                continue
            for k in CAMPS:
                if not low.startswith(k):
                    continue
                p = os.path.join(dp, f)
                mt = os.path.getmtime(p)
                if "__modelo_" in low:
                    role = "m:" + low.split("__modelo_", 1)[1][:-4]
                else:
                    role = "selected"
                key = (k, role)
                if key not in best or mt > best[key][0]:
                    best[key] = (mt, p)
    found = {k: {"selected": None, "models": {}} for k in CAMPS}
    for (k, role), (_mt, p) in best.items():
        if role == "selected":
            found[k]["selected"] = p
        else:
            found[k]["models"][role[2:]] = p
    return found


def npoints(path):
    with laspy.open(path) as f:
        return f.header.point_count


def check_dims(path):
    with laspy.open(path) as f:
        dims = list(f.header.point_format.dimension_names)
    if NDVI_DIM not in dims:
        sys.exit(f"ERROR: {path} does not have the dimension '{NDVI_DIM}'. Dimensions: {dims}")


def pair_chunks(pa, pb):
    with laspy.open(pa) as fa, laspy.open(pb) as fb:
        for ca, cb in zip(fa.chunk_iterator(CHUNK), fb.chunk_iterator(CHUNK)):
            yield ca, cb


def ndvi_valid(v):
    return np.isfinite(v) & (v >= -1.0) & (v <= 1.0)


def hist_quantile(h, bins, q):
    c = np.cumsum(h)
    tot = c[-1]
    if tot == 0:
        return np.nan
    t = q * tot
    i = min(int(np.searchsorted(c, t)), len(h) - 1)
    prev = c[i - 1] if i > 0 else 0
    frac = (t - prev) / max(h[i], 1)
    return float(bins[i] + frac * (bins[i + 1] - bins[i]))


def frac_below(h, bins, thr):
    c = np.cumsum(h)
    if c[-1] == 0:
        return np.nan
    e = int(round((thr - bins[0]) / (bins[1] - bins[0])))
    return float(c[e - 1] / c[-1]) if e > 0 else 0.0


# ----------------------------------------------------------------------------------------------
# ANALYSIS 1: differences between models
DX_BINS = np.linspace(0.0, 3.0, 1501)   # horizontal displacement, 2 mm
DN_BINS = np.linspace(0.0, 2.0, 401)    # |dNDVI|, 0.005


def compare_models(found, out_dir):
    print("\n=== ANALYSIS 1: differences between models ===", flush=True)
    rows, store = [], {}
    for k in CAMPS:
        sel = found[k]["selected"]
        if not sel:
            print(f"  [{k}] no final LAS, skipped")
            continue
        n_sel = npoints(sel)
        store[k] = {}
        for suf, lab in MODELS:
            mp = found[k]["models"].get(suf)
            if not mp:
                print(f"  [{k}] model {suf} is missing")
                continue
            if npoints(mp) != n_sel:
                print(f"  [{k}] {suf}: different number of points ({npoints(mp):,} vs {n_sel:,}); skipped")
                continue
            t0 = time.time()
            hx = np.zeros(len(DX_BINS) - 1, np.int64)
            hn = np.zeros(len(DN_BINS) - 1, np.int64)
            n = nn = 0
            sx = sn = ss = 0.0
            mx = mn = 0.0
            for a, b in pair_chunks(sel, mp):
                dxy = np.hypot(np.asarray(b.x) - np.asarray(a.x), np.asarray(b.y) - np.asarray(a.y))
                va, vb = np.asarray(a[NDVI_DIM], np.float64), np.asarray(b[NDVI_DIM], np.float64)
                ok = ndvi_valid(va) & ndvi_valid(vb)
                d = vb[ok] - va[ok]
                n += len(dxy); sx += float(dxy.sum()); mx = max(mx, float(dxy.max()) if len(dxy) else 0.0)
                hx += np.histogram(np.clip(dxy, 0, DX_BINS[-1]), bins=DX_BINS)[0]
                nn += len(d); sn += float(np.abs(d).sum()); ss += float(d.sum())
                if len(d):
                    mn = max(mn, float(np.abs(d).max()))
                    hn += np.histogram(np.clip(np.abs(d), 0, DN_BINS[-1]), bins=DN_BINS)[0]
            identical = (mx == 0.0 and mn == 0.0)
            r = dict(campana=k, modelo=lab, n_puntos=n, es_el_seleccionado="Yes" if identical else "No",
                     dxy_media_m=sx / max(n, 1), dxy_mediana_m=hist_quantile(hx, DX_BINS, 0.5),
                     dxy_p95_m=hist_quantile(hx, DX_BINS, 0.95), dxy_p99_m=hist_quantile(hx, DX_BINS, 0.99),
                     dxy_max_m=mx, dndvi_abs_media=sn / max(nn, 1), dndvi_signo_medio=ss / max(nn, 1),
                     dndvi_abs_mediana=hist_quantile(hn, DN_BINS, 0.5), dndvi_abs_p95=hist_quantile(hn, DN_BINS, 0.95),
                     dndvi_abs_max=mn, frac_dndvi_lt_0p01=frac_below(hn, DN_BINS, 0.01),
                     frac_dndvi_lt_0p05=frac_below(hn, DN_BINS, 0.05),
                     dxy_frac_lt_0p09=frac_below(hx, DX_BINS, 0.09))
            if identical:
                for c_ in ("dxy_mediana_m", "dxy_p95_m", "dxy_p99_m", "dndvi_abs_mediana", "dndvi_abs_p95"):
                    r[c_] = 0.0
                r["frac_dndvi_lt_0p01"] = r["frac_dndvi_lt_0p05"] = 1.0
                r["dxy_frac_lt_0p09"] = 1.0
            rows.append(r)
            store[k][lab] = (hx, hn, identical)
            print(f"  [{k}] {lab:16s} dxy media={r['dxy_media_m']:.3f} m  p95={r['dxy_p95_m']:.3f}  "
                  f"|dNDVI| media={r['dndvi_abs_media']:.4f}  {'(= selected model)' if identical else ''}"
                  f"  [{time.time()-t0:.0f}s]", flush=True)
    if not rows:
        return
    cols = ["campana", "modelo", "n_puntos", "es_el_seleccionado", "dxy_media_m", "dxy_mediana_m",
            "dxy_p95_m", "dxy_p99_m", "dxy_max_m", "dndvi_abs_media", "dndvi_signo_medio",
            "dndvi_abs_mediana", "dndvi_abs_p95", "dndvi_abs_max", "frac_dndvi_lt_0p01", "frac_dndvi_lt_0p05", "dxy_frac_lt_0p09"]
    write_csv(os.path.join(out_dir, "model_differences.csv"), cols, rows)

    cache = {}
    for k_ in store:
        for lab_, (hx_, hn_, id_) in store[k_].items():
            cache[f"{k_}|{lab_}|hx"] = hx_
            cache[f"{k_}|{lab_}|hn"] = hn_
            cache[f"{k_}|{lab_}|id"] = np.array(id_)
    np.savez_compressed(os.path.join(out_dir, "cache_models.npz"), **cache)
    plot_models(store, out_dir)


def rebin(h, bins, target_bins=60, xmax=None):
    """Regroups the histogram to have ~target_bins up to xmax (less noise in the tails)."""
    w = bins[1] - bins[0]
    xmax = xmax if xmax else bins[-1]
    f = max(1, int(round((xmax / target_bins) / w)))
    n = (len(h) // f) * f
    hh = h[:n].reshape(-1, f).sum(axis=1)
    edges = bins[:n + 1:f]
    return hh, 0.5 * (edges[1:] + edges[:-1])


def plot_models(store, out_dir):
    style()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for j, k in enumerate(CAMPS):
        sel_name = next((lab for lab, v in store.get(k, {}).items() if v[2]), "n/a")
        for i, (bins, lab_x) in enumerate([(DX_BINS, "Horizontal displacement between models (m)"),
                                           (DN_BINS, "Absolute NDVI difference")]):
            ax = axes[i, j]
            xmax = 0.0
            for lab, _ in [(m[1], m[0]) for m in MODELS]:
                if lab in store.get(k, {}) and not store[k][lab][2]:
                    xmax = max(xmax, hist_quantile(store[k][lab][i], bins, 0.9999))
            xmax = max(xmax * 1.05, bins[1] * 20)
            for mi, (suf, lab) in enumerate(MODELS):
                if k not in store or lab not in store[k] or store[k][lab][2]:
                    continue
                h = store[k][lab][i]
                tot = max(h.sum(), 1)
                hh, cc = rebin(h, bins, 60, xmax)
                share = np.where(hh > 0, hh / tot, np.nan)
                ax.step(cc, share, where="mid", color=CAT[mi])
            ax.set_yscale("log")
            ax.set_ylim(1e-6, 1)
            ax.set_xlim(0, xmax)
            ax.set_xlabel(lab_x)
            if j == 0:
                ax.set_ylabel("Share of points per bin")
            if i == 0:
                ax.set_title(f"{CAMP_LABEL[k]} (selected: {sel_name})")
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=CAT[mi], lw=1.8) for mi, _ in enumerate(MODELS)]
    fig.legend(handles, [m[1] for m in MODELS], loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Differences between each candidate model and the selected model", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save_fig(fig, out_dir, "fig_model_differences")


def replot_models(out_dir):
    z = np.load(os.path.join(out_dir, "cache_models.npz"))
    store = {}
    for key in z.files:
        k, lab, what = key.split("|")
        store.setdefault(k, {}).setdefault(lab, [None, None, None])
        idx = {"hx": 0, "hn": 1, "id": 2}[what]
        store[k][lab][idx] = bool(z[key]) if what == "id" else z[key]
    plot_models({k: {l: tuple(v) for l, v in d.items()} for k, d in store.items()}, out_dir)


# ----------------------------------------------------------------------------------------------
# ANALYSES 2 and 3: temporal by class + NDVI/height
NB = np.linspace(-1.0, 1.0, 401)       # 1D NDVI histogram (0.005)
NB2 = np.linspace(-1.0, 1.0, 201)      # 2D NDVI histogram (0.01)
CLASSES = ["ground", "understory", "above"]


def grid_geometry(paths, cell):
    mins, maxs = [], []
    for p in paths:
        with laspy.open(p) as f:
            mins.append(f.header.mins); maxs.append(f.header.maxs)
    x0 = np.floor(min(m[0] for m in mins)) - 1.0
    y0 = np.floor(min(m[1] for m in mins)) - 1.0
    x1 = np.ceil(max(m[0] for m in maxs)) + 1.0
    y1 = np.ceil(max(m[1] for m in maxs)) + 1.0
    nx, ny = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    return x0, y0, nx, ny


def flat_index(x, y, x0, y0, cell, nx, ny):
    ix = np.clip(((x - x0) / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(((y - y0) / cell).astype(np.int64), 0, ny - 1)
    return iy * nx + ix


def pass1(path, geo, cell):
    """Point count and minimum z per cell."""
    x0, y0, nx, ny = geo
    cnt = np.zeros(nx * ny, np.int64)
    minz = np.full(nx * ny, np.inf)
    with laspy.open(path) as f:
        for pts in f.chunk_iterator(CHUNK):
            flat = flat_index(np.asarray(pts.x), np.asarray(pts.y), x0, y0, cell, nx, ny)
            z = np.asarray(pts.z)
            o = np.argsort(flat, kind="stable")
            fs, zs = flat[o], z[o]
            st = np.r_[0, np.flatnonzero(np.diff(fs)) + 1]
            u = fs[st]
            minz[u] = np.minimum(minz[u], np.minimum.reduceat(zs, st))
            cnt[u] += np.diff(np.r_[st, len(fs)])
    return cnt.reshape(ny, nx), minz.reshape(ny, nx)


def fill_dtm(minz):
    from scipy import ndimage as ndi
    empty = ~np.isfinite(minz)
    if empty.all():
        return minz
    idx = ndi.distance_transform_edt(empty, return_distances=False, return_indices=True)
    return minz[tuple(idx)]


def temporal_analysis(found, out_dir, a):
    from scipy import ndimage as ndi
    print("\n=== ANALYSES 2-3: temporal by class and NDVI/height ===", flush=True)
    paths = {k: found[k]["selected"] for k in CAMPS}
    if not all(paths.values()):
        print("  final LAS files missing, skipped:", [k for k in CAMPS if not paths[k]])
        return
    for p in paths.values():
        check_dims(p)
    cell = a.dtm_cell
    geo = grid_geometry(list(paths.values()), cell)
    x0, y0, nx, ny = geo
    print(f"  common grid {nx}x{ny} cells of {cell} m", flush=True)

    cnt, dtm = {}, {}
    for k in CAMPS:
        t0 = time.time()
        c, mz = pass1(paths[k], geo, cell)
        cnt[k], dtm[k] = c, fill_dtm(mz)
        print(f"  [{k}] DTM and footprint: {time.time()-t0:.0f}s", flush=True)

    fp = np.ones((ny, nx), bool)
    for k in CAMPS:
        fp &= cnt[k] >= a.min_pts_cell
    fp = ndi.binary_opening(fp, structure=np.ones((3, 3)))
    fp_area = float(fp.sum()) * cell * cell
    fp_rows = []
    for k in CAMPS:
        occ = float((cnt[k] >= a.min_pts_cell).sum()) * cell * cell
        fp_rows.append(dict(campana=k, area_nube_m2=occ, area_huella_comun_m2=fp_area,
                            pct_nube_en_huella=100 * fp_area / occ if occ else np.nan))
    write_csv(os.path.join(out_dir, "common_footprint.csv"),
              ["campana", "area_nube_m2", "area_huella_comun_m2", "pct_nube_en_huella"], fp_rows)
    print(f"  common footprint: {fp_area/1e4:.3f} ha", flush=True)

    gmax, umax = a.ground_max, a.under_max
    HB = np.arange(0.0, a.height_max + 1e-9, 0.05)
    acc = {}
    for k in CAMPS:
        t0 = time.time()
        S = {c: dict(n=0, s=0.0, s2=0.0, mn=np.inf, mx=-np.inf, h=np.zeros(len(NB) - 1, np.int64))
             for c in CLASSES}
        H2 = np.zeros((len(HB) - 1, len(NB2) - 1), np.int64)
        n_tot = n_in = n_bad = 0
        with laspy.open(paths[k]) as f:
            for pts in f.chunk_iterator(CHUNK):
                x, y, z = np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)
                v = np.asarray(pts[NDVI_DIM], np.float64)
                flat = flat_index(x, y, x0, y0, cell, nx, ny)
                n_tot += len(x)
                inside = fp.ravel()[flat]
                n_in += int(inside.sum())
                ok = inside & ndvi_valid(v)
                n_bad += int((inside & ~ndvi_valid(v)).sum())
                if not ok.any():
                    continue
                h = np.clip(z[ok] - dtm[k].ravel()[flat[ok]], 0, None)
                vv = v[ok]
                cls = np.where(h < gmax, 0, np.where(h < umax, 1, 2))
                for ci, cn in enumerate(CLASSES):
                    m = cls == ci
                    if not m.any():
                        continue
                    q = vv[m]
                    s = S[cn]
                    s["n"] += len(q); s["s"] += float(q.sum()); s["s2"] += float((q * q).sum())
                    s["mn"] = min(s["mn"], float(q.min())); s["mx"] = max(s["mx"], float(q.max()))
                    s["h"] += np.histogram(q, bins=NB)[0]
                m2 = h <= a.height_max
                H2 += np.histogram2d(h[m2], vv[m2], bins=[HB, NB2])[0].astype(np.int64)
        acc[k] = (S, H2)
        print(f"  [{k}] {n_in:,} of {n_tot:,} points in the common footprint, {n_bad:,} without valid NDVI  "
              f"[{time.time()-t0:.0f}s]", flush=True)

    # cache so that figures can be redrawn without re-reading the clouds
    cache = {"HB": HB}
    for k in CAMPS:
        S_, H2_ = acc[k]
        cache[f"{k}|H2"] = H2_
        for cn in CLASSES:
            cache[f"{k}|{cn}|h"] = S_[cn]["h"]
            cache[f"{k}|{cn}|st"] = np.array([S_[cn]["n"], S_[cn]["s"], S_[cn]["s2"], S_[cn]["mn"], S_[cn]["mx"]], float)
    np.savez_compressed(os.path.join(out_dir, "cache_temporal.npz"), gmax=gmax, umax=umax, **cache)
    plot_temporal(acc, out_dir, gmax, umax, HB, a.min_pts_hbin)


def replot_temporal(out_dir, a):
    z = np.load(os.path.join(out_dir, "cache_temporal.npz"))
    acc = {}
    for k in CAMPS:
        S = {}
        for cn in CLASSES:
            st = z[f"{k}|{cn}|st"]
            S[cn] = dict(n=int(st[0]), s=float(st[1]), s2=float(st[2]), mn=float(st[3]), mx=float(st[4]), h=z[f"{k}|{cn}|h"])
        acc[k] = (S, z[f"{k}|H2"])
    plot_temporal(acc, out_dir, float(z["gmax"]), float(z["umax"]), z["HB"], a.min_pts_hbin)

def plot_temporal(acc, out_dir, gmax, umax, HB, min_pts_hbin):
    # --- statistics table
    rows = []
    for k in CAMPS:
        S, _ = acc[k]
        tot = sum(S[c]["n"] for c in CLASSES)
        for cn in CLASSES:
            s = S[cn]
            if s["n"] == 0:
                continue
            mean = s["s"] / s["n"]
            std = np.sqrt(max(s["s2"] / s["n"] - mean ** 2, 0.0))
            mode = float(0.5 * (NB[np.argmax(s["h"])] + NB[np.argmax(s["h"]) + 1]))
            rows.append(dict(campana=k, clase=cn, n_puntos=s["n"], pct_puntos=100 * s["n"] / tot,
                             mean=mean, median=hist_quantile(s["h"], NB, 0.5), mode=mode,
                             min=s["mn"], max=s["mx"], p5=hist_quantile(s["h"], NB, 0.05),
                             p95=hist_quantile(s["h"], NB, 0.95), std=std))
    cols = ["campana", "clase", "n_puntos", "pct_puntos", "mean", "median", "mode", "min", "max", "p5", "p95", "std"]
    write_csv(os.path.join(out_dir, "ndvi_stats_by_class_and_epoch.csv"), cols, rows)
    for r in rows:
        print(f"  {r['campana']:9s} {r['clase']:11s} n={r['n_puntos']:>11,}  mean={r['mean']:.3f} "
              f"median={r['median']:.3f} mode={r['mode']:.3f} min={r['min']:.3f} max={r['max']:.3f}")

    # --- temporal figure
    style()
    cn_label = {"ground": f"Ground (height < {gmax:g} m)",
                "understory": f"Understory ({gmax:g} to {umax:g} m)",
                "above": f"Above {umax:g} m"}
    shown = [c for c in ("ground", "understory") if any(r["clase"] == c for r in rows)]
    fig, axes = plt.subplots(len(shown), 2, figsize=(10, 3.6 * len(shown)), squeeze=False)
    mid = 0.5 * (NB[1:] + NB[:-1])
    for i, cn in enumerate(shown):
        ax = axes[i, 0]
        for k in CAMPS:
            h = acc[k][0][cn]["h"]
            if h.sum() == 0:
                continue
            ax.plot(mid, h / h.sum() / (NB[1] - NB[0]), color=EPOCH_COLOR[k], label=CAMP_LABEL[k])
        ax.set_title(cn_label[cn]); ax.set_xlabel("NDVI"); ax.set_ylabel("Density")
        ax.set_xlim(-0.2, 1.0)
        ax.legend()
        ax = axes[i, 1]
        xs = np.arange(len(CAMPS))
        for stat, mk, lab in (("mean", "o", "Mean"), ("median", "s", "Median"), ("mode", "D", "Mode")):
            ys = [next((r[stat] for r in rows if r["campana"] == k and r["clase"] == cn), np.nan) for k in CAMPS]
            ax.plot(xs, ys, marker=mk, markersize=6, color={"mean": CAT[0], "median": CAT[1], "mode": CAT[2]}[stat],
                    label=lab)
        lo = [next((r["p5"] for r in rows if r["campana"] == k and r["clase"] == cn), np.nan) for k in CAMPS]
        hi = [next((r["p95"] for r in rows if r["campana"] == k and r["clase"] == cn), np.nan) for k in CAMPS]
        ax.fill_between(xs, lo, hi, color=GRID, alpha=0.7, label="P5 to P95", linewidth=0)
        for stat, mk, lab in (("min", "v", "Min"), ("max", "^", "Max")):
            ys = [next((r[stat] for r in rows if r["campana"] == k and r["clase"] == cn), np.nan) for k in CAMPS]
            ax.plot(xs, ys, marker=mk, markersize=5, linestyle="none", color=INK2, label=lab)
        ax.set_xticks(xs); ax.set_xticklabels([CAMP_LABEL[k] for k in CAMPS])
        ax.set_ylabel("NDVI"); ax.set_title(cn_label[cn] + ": statistics")
        ax.set_ylim(-0.15, 1.0)
    h_, l_ = axes[0, 1].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_fig(fig, out_dir, "fig_ndvi_temporal_by_class")

    # --- NDVI versus height
    hm = 0.5 * (HB[1:] + HB[:-1])
    nm = 0.5 * (NB2[1:] + NB2[:-1])
    med_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    curves = {}
    for j, k in enumerate(CAMPS):
        H2 = acc[k][1].astype(float)
        tot = H2.sum(axis=1)
        good = tot >= min_pts_hbin
        col = np.where(tot[:, None] > 0, H2 / np.maximum(tot[:, None], 1), np.nan)
        col[~good, :] = np.nan
        ax = axes[j]
        pm = ax.pcolormesh(HB, NB2, col.T, cmap="viridis", shading="flat", rasterized=True)
        c = np.cumsum(H2, axis=1)
        q = {}
        for qn, qq in (("p25", .25), ("median", .5), ("p75", .75)):
            idx = np.array([np.searchsorted(c[i], qq * tot[i]) if tot[i] > 0 else 0 for i in range(len(tot))])
            q[qn] = np.where(good, nm[np.clip(idx, 0, len(nm) - 1)], np.nan)
        curves[k] = q
        ax.plot(hm, q["median"], color="white", linewidth=2.6)
        ax.plot(hm, q["median"], color=INK, linewidth=1.2)
        ax.set_title(CAMP_LABEL[k]); ax.set_xlabel("Height above ground (m)")
        ax.set_ylim(-0.2, 1.0)
        ax.grid(False)
        if j == 0:
            ax.set_ylabel("NDVI")
        for i in range(len(hm)):
            if good[i]:
                med_rows.append(dict(campana=k, altura_centro_m=hm[i], n_puntos=int(tot[i]),
                                     ndvi_p25=q["p25"][i], ndvi_mediana=q["median"][i], ndvi_p75=q["p75"][i]))
    cb = fig.colorbar(pm, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Share of points within the height bin")
    save_fig(fig, out_dir, "fig_ndvi_vs_height_density")
    write_csv(os.path.join(out_dir, "ndvi_vs_height_median.csv"),
              ["campana", "altura_centro_m", "n_puntos", "ndvi_p25", "ndvi_mediana", "ndvi_p75"], med_rows)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for k in CAMPS:
        q = curves[k]
        ax.fill_between(hm, q["p25"], q["p75"], color=EPOCH_COLOR[k], alpha=0.18, linewidth=0)
        ax.plot(hm, q["median"], color=EPOCH_COLOR[k], label=CAMP_LABEL[k])
    ax.set_xlabel("Height above ground (m)"); ax.set_ylabel("NDVI (median, band = interquartile range)")
    ax.set_ylim(-0.2, 1.0)
    ax.legend()
    save_fig(fig, out_dir, "fig_ndvi_vs_height_median")


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=ROOT_DEFAULT, help="Folder in which to search for the LAS files (recursive).")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--only", choices=["models", "temporal"], default=None)
    ap.add_argument("--dry-run", action="store_true", help="Only list the files found.")
    ap.add_argument("--replot", action="store_true", help="Redraw the figures from the caches (without re-reading the clouds).")
    for k in CAMPS:
        ap.add_argument(f"--las-{k}", default=None, help=f"Final LAS of {k} (overrides the search).")
    ap.add_argument("--ground-max", type=float, default=0.2, help="Maximum height of the ground class (m).")
    ap.add_argument("--under-max", type=float, default=2.0, help="Maximum height of the understory class (m).")
    ap.add_argument("--dtm-cell", type=float, default=0.5, help="Cell size of the DTM and of the footprint (m).")
    ap.add_argument("--min-pts-cell", type=int, default=10, help="Minimum points for a cell to count.")
    ap.add_argument("--min-pts-hbin", type=int, default=2000, help="Minimum points per height bin (median curves).")
    ap.add_argument("--height-max", type=float, default=4.0, help="Maximum height in the NDVI/height plot (m).")
    a = ap.parse_args()

    if a.replot:
        os.makedirs(a.out, exist_ok=True)
        style()
        if a.only in (None, "models") and os.path.exists(os.path.join(a.out, "cache_models.npz")):
            replot_models(a.out)
        if a.only in (None, "temporal") and os.path.exists(os.path.join(a.out, "cache_temporal.npz")):
            replot_temporal(a.out, a)
        return
    found = discover(a.root)
    for k in CAMPS:
        o = getattr(a, f"las_{k}")
        if o:
            found[k]["selected"] = o

    print("Files found:")
    for k in CAMPS:
        print(f"  [{k}] selected: {found[k]['selected']}")
        for suf, lab in MODELS:
            print(f"        {lab:16s}: {found[k]['models'].get(suf)}")
    if a.dry_run:
        return
    os.makedirs(a.out, exist_ok=True)
    if a.only in (None, "models"):
        compare_models(found, a.out)
    if a.only in (None, "temporal"):
        temporal_analysis(found, a.out, a)
    print("\nDone. Outputs in:", a.out)


if __name__ == "__main__":
    main()
