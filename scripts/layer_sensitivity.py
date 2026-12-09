#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Sensitivity of the attributes assigned to the cloud to the layer used for the registration
.

For each campaign it uses the fusion.las produced by run_combos.py for the reference
(ndvi_orig) and for every candidate layer. The fused clouds keep the number and the ORDER of the
points of the input cloud, X,Y already contain the correction of each registration and Z is not
modified, so point i is the same physical point in all of them.

1) A random sample of N points per campaign (fixed seed) is drawn, stratified by height
   above ground (ground < 0.2 m, understory 0.2-2 m, above >= 2 m; height relative to the lowest
   point of its 0.5 m cell, as in discussion_analysis.py; cells with < 10 points are excluded).
2) For every candidate, the horizontal displacement of each sampled point with respect to the
   reference registration is computed from X,Y (mean, P95, max).
3) The NDVI of the orthomosaic and the five bands are re-sampled (bilinear, same sampler as the
   fusion) from the ORIGINAL rasters at the position of each point under each registration. The
   fused LAS cannot be used for this: its raster_value holds the value of the candidate layer.
   The absolute difference with respect to the reference is summarised by mean, P95 and max, raw and
   divided by the standard deviation of the attribute in the reference sample.
4) For the NDVI, per height class: mean absolute difference (pointwise) and mean signed difference
   (bias of the class mean), both compared with the change of the mean NDVI of that class between
   consecutive campaigns (reference registration).

Usage (from the repository root):
  python scripts/layer_sensitivity.py --combos-root results/combos --tif-dir tifs --out-dir results/layer_sensitivity --n 100000
Expected layout: <combos-root>/<campaign>/<combination>/fusion.las and log.txt
(campaign = preburn, postburn, recovery). Bands: <tif-dir>/1_* (pre), 2_* (post), 3_* (recov).
"""
import argparse
import glob
import math
import os
import re
import sys

import laspy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tif_las_registration.apply_fusion import _load_raster_band, _sample_bilinear  # noqa: E402

CAMPS = {"preburn": "1_", "postburn": "2_", "recovery": "3_"}
ORDER = ["preburn", "postburn", "recovery"]
ATTRS = ["ndvi", "blue", "green", "red", "rededge", "nir"]
CLASSES = ["ground", "understory", "above"]
REFERENCE = "ndvi_orig"


# ------------------------------------------------------------------ helpers --
def find_bands(tif_dir, prefix):
    """Maps attribute -> GeoTIFF of the campaign (by the file name)."""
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


def qc_passed(log_path):
    if not os.path.isfile(log_path):
        return None
    m = re.search(r"reliable\?:\s+(YES|NO)", open(log_path, encoding="utf-8", errors="replace").read())
    return m.group(1) if m else None


def read_xyz(path):
    las = laspy.read(path)
    h = las.header
    x = las.X.astype(np.float64) * h.scales[0] + h.offsets[0]
    y = las.Y.astype(np.float64) * h.scales[1] + h.offsets[1]
    z = las.Z.astype(np.float64) * h.scales[2] + h.offsets[2]
    return x, y, z


def read_xy_at(path, idx):
    las = laspy.read(path)
    h = las.header
    X, Y = np.asarray(las.X), np.asarray(las.Y)
    return (X[idx].astype(np.float64) * h.scales[0] + h.offsets[0],
            Y[idx].astype(np.float64) * h.scales[1] + h.offsets[1])


def heights(x, y, z, cell=0.5, min_pts=10):
    """Height above the lowest point of its cell; mask of cells with enough points."""
    x0, y0 = x.min(), y.min()
    nx = int(np.ceil((x.max() - x0) / cell)) + 1
    ny = int(np.ceil((y.max() - y0) / cell)) + 1
    ix = np.clip(((x - x0) / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(((y - y0) / cell).astype(np.int64), 0, ny - 1)
    flat = iy * nx + ix
    mn = np.full(nx * ny, np.inf)
    np.minimum.at(mn, flat, z)
    cnt = np.bincount(flat, minlength=nx * ny)
    return np.clip(z - mn[flat], 0, None), cnt[flat] >= min_pts


def stratified_sample(h, ok, n, ground_max, under_max, seed):
    rng = np.random.default_rng(seed)
    cls = np.where(h < ground_max, 0, np.where(h < under_max, 1, 2))
    per = n // 3
    pick = []
    for c in range(3):
        cand = np.flatnonzero(ok & (cls == c))
        pick.append(rng.choice(cand, min(per, cand.size), replace=False))
    idx = np.sort(np.concatenate(pick))
    return idx, cls[idx]


def stats(d):
    d = d[np.isfinite(d)]
    if d.size == 0:
        return (math.nan,) * 3
    return float(d.mean()), float(np.percentile(d, 95)), float(d.max())


# --------------------------------------------------------------------- main --
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--combos-root", required=True)
    ap.add_argument("--tif-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=100_000, help="Sample size per campaign")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", default=REFERENCE)
    ap.add_argument("--ground-max", type=float, default=0.2)
    ap.add_argument("--under-max", type=float, default=2.0)
    ap.add_argument("--campaigns", default=",".join(ORDER))
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    rows_disp, rows_attr, rows_ndvi_cls, class_mean = [], [], [], {}
    for camp in [c.strip() for c in a.campaigns.split(",")]:
        croot = os.path.join(a.combos_root, camp)
        cands = sorted(d for d in os.listdir(croot)
                       if os.path.isfile(os.path.join(croot, d, "fusion.las")))
        if a.reference not in cands:
            print(f"[{camp}] reference {a.reference} not found, skipped")
            continue
        print(f"\n=== {camp}: {len(cands)} fused clouds ===", flush=True)
        bands = find_bands(a.tif_dir, CAMPS[camp])
        rasters = {k: _load_raster_band(p) for k, p in bands.items()}  # arr, inv_transform, nodata, crs

        xr, yr, zr = read_xyz(os.path.join(croot, a.reference, "fusion.las"))
        h, ok = heights(xr, yr, zr)
        idx, cls = stratified_sample(h, ok, a.n, a.ground_max, a.under_max, a.seed)
        print(f"  sample: {len(idx):,} points ("
              + ", ".join(f"{CLASSES[c]} {int((cls == c).sum()):,}" for c in range(3)) + ")")
        xref, yref = xr[idx], yr[idx]
        del xr, yr, zr, h

        def sample_all(x, y):
            out = {}
            for k, (arr, inv, nod, _crs) in rasters.items():
                v, _m = _sample_bilinear(arr, inv, nod, x, y)
                v = v.astype(np.float64)
                if k == "ndvi":
                    v[(v < -1) | (v > 1)] = np.nan
                out[k] = v
            return out

        ref_vals = sample_all(xref, yref)
        sd = {k: float(np.nanstd(v)) for k, v in ref_vals.items()}
        class_mean[camp] = {CLASSES[c]: float(np.nanmean(ref_vals["ndvi"][cls == c])) for c in range(3)}

        for name in cands:
            qc = qc_passed(os.path.join(croot, name, "log.txt"))
            if name == a.reference:
                continue
            x, y = read_xy_at(os.path.join(croot, name, "fusion.las"), idx)
            dxy = np.hypot(x - xref, y - yref)
            mean_d, p95_d, max_d = stats(dxy)
            rows_disp.append(dict(campaign=camp, layer=name, qc=qc, n=len(idx),
                                  disp_mean_m=mean_d, disp_p95_m=p95_d, disp_max_m=max_d))
            vals = sample_all(x, y)
            for k in ATTRS:
                d = np.abs(vals[k] - ref_vals[k])
                m, p, mx = stats(d)
                rows_attr.append(dict(campaign=camp, layer=name, qc=qc, attribute=k,
                                      n_valid=int(np.isfinite(d).sum()),
                                      mean=m, p95=p, max=mx, sd_ref=sd[k],
                                      mean_over_sd=m / sd[k], p95_over_sd=p / sd[k], max_over_sd=mx / sd[k]))
            dn = np.abs(vals["ndvi"] - ref_vals["ndvi"])
            for c in range(3):
                m, p, mx = stats(dn[cls == c])
                sg = vals["ndvi"][cls == c] - ref_vals["ndvi"][cls == c]
                rows_ndvi_cls.append(dict(campaign=camp, layer=name, qc=qc, height_class=CLASSES[c],
                                          mean_abs_dndvi=m, p95_abs_dndvi=p, max_abs_dndvi=mx,
                                          mean_signed_dndvi=float(np.nanmean(sg)),
                                          mean_ndvi_candidate=float(np.nanmean(vals["ndvi"][cls == c])),
                                          mean_ndvi_reference=float(np.nanmean(ref_vals["ndvi"][cls == c]))))
            print(f"  {name:<18} QC={qc}  disp mean/P95/max = {mean_d:.3f}/{p95_d:.3f}/{max_d:.3f} m  "
                  f"|dNDVI| mean = {rows_attr[-6]['mean']:.4f}", flush=True)

    # NDVI change between consecutive campaigns (reference registration), by height class
    chg = []
    pairs = [(ORDER[i], ORDER[i + 1]) for i in range(len(ORDER) - 1)]
    for c1, c2 in pairs:
        if c1 in class_mean and c2 in class_mean:
            for cl in CLASSES:
                chg.append(dict(from_campaign=c1, to_campaign=c2, height_class=cl,
                                mean_ndvi_from=class_mean[c1][cl], mean_ndvi_to=class_mean[c2][cl],
                                abs_change=abs(class_mean[c2][cl] - class_mean[c1][cl])))
    smallest = {}
    for r in chg:
        smallest[r["height_class"]] = min(smallest.get(r["height_class"], math.inf), r["abs_change"])
    for r in rows_ndvi_cls:
        s = smallest.get(r["height_class"], math.nan)
        r["ratio_to_smallest_campaign_change"] = r["mean_abs_dndvi"] / s if s else math.nan
        r["signed_over_smallest_campaign_change"] = r["mean_signed_dndvi"] / s if s else math.nan

    tables = {"displacement": rows_disp, "attributes": rows_attr,
              "ndvi_by_height_class": rows_ndvi_cls, "ndvi_campaign_change": chg}
    try:
        import pandas as pd
        with pd.ExcelWriter(os.path.join(a.out_dir, "layer_sensitivity.xlsx")) as xw:
            for sh, rows in tables.items():
                pd.DataFrame(rows).to_excel(xw, sheet_name=sh, index=False)
        print("\nWritten:", os.path.join(a.out_dir, "layer_sensitivity.xlsx"))
    except Exception as e:  # noqa
        import csv
        print(f"\nCould not write xlsx ({e}); writing CSV instead")
        for sh, rows in tables.items():
            if rows:
                with open(os.path.join(a.out_dir, f"layer_sensitivity_{sh}.csv"), "w", newline="",
                          encoding="utf-8-sig") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter=";")
                    w.writeheader()
                    w.writerows(rows)


if __name__ == "__main__":
    main()
