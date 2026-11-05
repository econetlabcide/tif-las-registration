#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Runs the registration/fusion pipeline on EVERY raster in a folder (those
produced by make_band_combos.py, plus optionally the original NDVI as a
baseline) and summarises the results in a comparable table.

For each combination it saves, in <out-root>\\<campaign>\\<combination>\\ :
  log.txt, the pipeline's control images and fusion.las (if the QC passes).

It then compares the combinations using:
  1) the pipeline's own metrics (validation RMSE/P95, inliers,
     tiles, reliable?),
  2) how far their total translation lies from that of the original NDVI, and
  3) a fusion diagnostic that is INDEPENDENT of the registration: with the
     cloud already corrected, the original NDVI is sampled at each point and
     correlated with the cloud's own RGB greenness (G/(R+G+B)). It reports the
     correlation at zero offset (fus_r0) and how far the cloud would have to
     be moved to maximise it (fus_off_m): 0 m = perfectly aligned fusion.

The pipeline parameters for each campaign are the ones that already worked.
Usage (from any folder):
  python run_combos.py --campaign preburn ^
     --project-dir "C:\\ruta\\al\\repositorio\\tif-las-registration" ^
     --las "D:\\datos\\preburn.las" ^
     --combos-dir "D:\\datos\\combos\\preburn" --prefix pre ^
     --baseline-tif "D:\\datos\\preburn_ndvi.tif" ^
     --out-root "D:\\resultados\\combos"
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

COMMON = ["--fine-gsd", "0.09", "--coarse-gsd", "0.4", "--n-tiles-x", "5",
          "--n-tiles-y", "5", "--max-tile-std-m", "0.2", "--try-cpd"]
CAMPAIGNS = {
    "preburn": ["--coarse-search-margin", "10", "--assume-las-crs", "EPSG:32630"],
    "recovery": ["--coarse-search-margin", "20", "--assume-las-crs", "EPSG:32630"],
    "postburn": ["--coarse-search-margin", "60", "--use-blob-correspondences",
                 "--spatial-consistency-cell", "30", "--blob-min-area-m2", "0.1",
                 "--blob-min-solidity", "0.3", "--blob-distance-tolerance-m", "1.5",
                 "--outlier-max-abs-m", "0.7"],
}
NAN = float("nan")


# ------------------------------------------------------------- log parsing --
def _f(m, g=1):
    return float(m.group(g)) if m else NAN


def parse_log(path):
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    d = dict(status="no_result", qc="", model="", coarse_dx=NAN, coarse_dy=NAN,
             fine_dx=NAN, fine_dy=NAN, rot_deg=NAN, rmse=NAN, p95=NAN, inl=NAN,
             inl_tot=NAN, tiles=NAN, tiles_tot=NAN, rej=NAN, rej_tot=NAN,
             tile_std_dx=NAN, tile_std_dy=NAN, icp_extra=NAN, motivos="")
    if "Traceback" in txt:
        last = [l for l in txt.strip().splitlines() if l.strip()][-1]
        d["status"] = "ERROR: " + last[:80]
    m = re.search(r"reliable\?:\s+(YES|NO)", txt)
    if m:
        d["qc"] = m.group(1)
        d["status"] = "ok"
    m = re.search(r"^Selected model:\s+(\S+)", txt, re.M)
    d["model"] = m.group(1) if m else ""
    m = re.search(r"Initial \(coarse\) shift:\s+X = ([-+]?\d+\.\d+) m\s+Y = ([-+]?\d+\.\d+) m", txt)
    if m:
        d["coarse_dx"], d["coarse_dy"] = float(m.group(1)), float(m.group(2))
    for row in re.finditer(r"^\s+(traslacion|rigido|similitud|afin)\s+(\d)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*$", txt, re.M):
        if row.group(1) == d["model"]:
            d["fine_dx"], d["fine_dy"], d["rot_deg"] = float(row.group(3)), float(row.group(4)), float(row.group(5))
    d["rmse"] = _f(re.search(r"Validation RMSE:\s+([\d.]+) m", txt))
    d["p95"] = _f(re.search(r"Validation P95:\s+([\d.]+) m", txt))
    m = re.search(r"Inliers:\s+(\d+) / (\d+)", txt)
    if m:
        d["inl"], d["inl_tot"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"Tiles with enough correspondences: (\d+) / (\d+)", txt)
    if m:
        d["tiles"], d["tiles_tot"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"Rejected: (\d+) / (\d+)", txt)
    if m:
        d["rej"], d["rej_tot"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"std: dx=([\d.]+) m, dy=([\d.]+) m", txt)
    if m:
        d["tile_std_dx"], d["tile_std_dy"] = float(m.group(1)), float(m.group(2))
    d["icp_extra"] = _f(re.search(r"ICP cross-check \(extra residual\):\s+([\d.]+) m", txt))
    m = re.search(r"Reasons:\n((?:\s+- .*\n?)+)", txt)
    if m:
        d["motivos"] = " | ".join(s.strip(" -") .strip()[:70] for s in m.group(1).strip().splitlines())
    return d


def total_shift(d):
    """Translation of the final model (raw cloud -> TIF). The pipeline's 'coarse' shift
    is NOT added: it is only a working pre-shift that is later undone."""
    fx = d["fine_dx"] if not math.isnan(d["fine_dx"]) else NAN
    fy = d["fine_dy"] if not math.isnan(d["fine_dy"]) else NAN
    return (fx, fy)


# ------------------------------------------------- fusion diagnostic (NDVI) --
def load_ref(path):
    import rasterio
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float32)
        nod, tr = src.nodata, src.transform
    if nod is not None:
        a[a == np.float32(nod)] = np.nan
    a[~np.isfinite(a)] = np.nan
    a[(a < -1) | (a > 1)] = np.nan
    return a, tr


def las_sample(path, n, seed=0):
    import laspy
    las = laspy.read(path)
    x, y = np.asarray(las.x), np.asarray(las.y)
    r = np.asarray(las.red, dtype=np.float64)
    g = np.asarray(las.green, dtype=np.float64)
    b = np.asarray(las.blue, dtype=np.float64)
    s = r + g + b
    ok = s > 0
    gr = np.full(len(x), np.nan)
    gr[ok] = g[ok] / s[ok]
    idx = np.random.default_rng(seed).choice(len(x), min(n, len(x)), replace=False)
    return x[idx], y[idx], gr[idx]


def sample_raster(ref, tr, x, y, ox=0.0, oy=0.0):
    from scipy.ndimage import map_coordinates
    inv = ~tr
    xx, yy = x + ox, y + oy
    col = inv.a * xx + inv.b * yy + inv.c - 0.5
    row = inv.d * xx + inv.e * yy + inv.f - 0.5
    return map_coordinates(ref, [row, col], order=1, mode="constant", cval=np.nan)


def pearson(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 1000:
        return NAN
    a, b = a[ok], b[ok]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return NAN
    return float(np.corrcoef(a, b)[0, 1])


def fusion_diag(las_path, ref, tr, n=150_000, radius=1.0, step=0.1):
    x, y, gr = las_sample(las_path, n)
    r0 = pearson(sample_raster(ref, tr, x, y), gr)
    best = (r0, 0.0, 0.0)
    offs = np.arange(-radius, radius + 1e-9, step)
    for ox in offs:
        for oy in offs:
            r = pearson(sample_raster(ref, tr, x, y, ox, oy), gr)
            if not math.isnan(r) and (math.isnan(best[0]) or r > best[0]):
                best = (r, float(ox), float(oy))
    return dict(fus_r0=r0, fus_rbest=best[0], fus_ox=best[1], fus_oy=best[2],
                fus_off_m=math.hypot(best[1], best[2]),
                fus_gain=(best[0] - r0) if not math.isnan(r0) else NAN)


# -------------------------------------------------------------- execution --
def run_one(name, tif, args, ref, tr):
    outdir = os.path.join(args.out_root, args.campaign, name)
    os.makedirs(outdir, exist_ok=True)
    log = os.path.join(outdir, "log.txt")
    out_las = os.path.join(outdir, "fusion.las")
    diag_json = os.path.join(outdir, "fusion_diag.json")
    done = os.path.isfile(log) and re.search(
        r"reliable\?:\s+(YES|NO)", open(log, "r", encoding="utf-8", errors="replace").read())
    if args.skip_existing and done:
        print(f"[{name}] log already exists; reusing it")
    else:
        cmd = [sys.executable, "-m", "tif_las_registration.pipeline", "--tif", tif,
               "--las", args.las, "--out", out_las, "--viz-dir", outdir] \
              + COMMON + CAMPAIGNS[args.campaign]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        t0 = time.time()
        print(f"[{name}] running pipeline ...", flush=True)
        with open(log, "w", encoding="utf-8") as fh:
            subprocess.run(cmd, cwd=args.project_dir, env=env, stdout=fh,
                           stderr=subprocess.STDOUT)
        print(f"[{name}] finished in {(time.time()-t0)/60:.1f} min", flush=True)
    d = parse_log(log)
    d["name"] = name
    diag = dict(fus_r0=NAN, fus_rbest=NAN, fus_ox=NAN, fus_oy=NAN, fus_off_m=NAN, fus_gain=NAN)
    if os.path.isfile(diag_json):
        diag.update(json.load(open(diag_json)))
    elif os.path.isfile(out_las) and ref is not None:
        try:
            print(f"[{name}] fusion diagnostic ...", flush=True)
            diag.update(fusion_diag(out_las, ref, tr))
            json.dump(diag, open(diag_json, "w"))
        except Exception as e:  # noqa
            print(f"[{name}] could not evaluate the fusion: {e}")
    if args.delete_las and os.path.isfile(out_las):
        os.remove(out_las)
    d.update(diag)
    return d


def fmt(v, nd=3, width=8):
    if isinstance(v, str):
        return f"{v:>{width}}"
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return f"{'-':>{width}}"
    if isinstance(v, int):
        return f"{v:>{width}d}"
    return f"{v:>{width}.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", required=True, choices=list(CAMPAIGNS))
    ap.add_argument("--project-dir", required=True,
                    help="Folder from which 'python -m tif_las_registration.pipeline' is launched")
    ap.add_argument("--las", required=True)
    ap.add_argument("--combos-dir", required=True)
    ap.add_argument("--prefix", required=True, help="Prefix of the .tif files (e.g. pre)")
    ap.add_argument("--baseline-tif", default=None, help="Original NDVI (baseline)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--only", default=None, help="Combinations to run, separated by commas")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Do not repeat those that already have a log with a result")
    ap.add_argument("--delete-las", action="store_true",
                    help="Delete fusion.las after evaluating it (saves disk space)")
    ap.add_argument("--no-fusion-eval", action="store_true")
    args = ap.parse_args(argv)
    # The pipeline is launched with cwd=--project-dir: relative paths would no longer point to
    # where the user expects. They are made absolute (those already absolute are unchanged).
    for _k in ("project_dir", "las", "combos_dir", "baseline_tif", "out_root"):
        if getattr(args, _k):
            setattr(args, _k, os.path.abspath(getattr(args, _k)))

    items = []
    if args.baseline_tif:
        items.append(("ndvi_orig", args.baseline_tif))
    for f in sorted(glob.glob(os.path.join(args.combos_dir, f"{args.prefix}_*.tif"))):
        items.append((os.path.basename(f)[len(args.prefix) + 1:-4], f))
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        items = [it for it in items if it[0] in keep]
    if not items:
        sys.exit("There are no rasters to run.")
    print(f"Campaign {args.campaign}: {len(items)} rasters -> {[n for n,_ in items]}\n")

    ref = tr = None
    unreg = NAN
    if not args.no_fusion_eval:
        ref_path = args.baseline_tif or next((p for n, p in items if n == "ndvi"), None)
        if ref_path:
            ref, tr = load_ref(ref_path)
            try:
                x, y, gr = las_sample(args.las, 150_000)
                unreg = pearson(sample_raster(ref, tr, x, y), gr)
                print(f"Fusion reference: {os.path.basename(ref_path)}; "
                      f"r(NDVI, RGB greenness) with the UNREGISTERED cloud = {unreg:.3f}\n")
            except Exception as e:  # noqa
                print(f"Could not compute the unregistered reference: {e}")

    rows = [run_one(n, p, args, ref, tr) for n, p in items]

    base = next((r for r in rows if r["name"] == "ndvi_orig"), None) \
        or next((r for r in rows if r["name"] == "ndvi"), None)
    for r in rows:
        r["dist_to_ndvi_m"] = NAN
        if base and r["qc"] and base["qc"]:
            bx, by = total_shift(base)
            rx, ry = total_shift(r)
            if not any(math.isnan(v) for v in (bx, by, rx, ry)):
                r["dist_to_ndvi_m"] = math.hypot(rx - bx, ry - by)

    def key(r):
        off = r["fus_off_m"] if not math.isnan(r["fus_off_m"]) else 9.0
        rm = r["rmse"] if not math.isnan(r["rmse"]) else 9.0
        return (0 if r["qc"] == "YES" else 1, off, rm)
    rows.sort(key=key)

    csv_path = os.path.join(args.out_root, args.campaign, f"resumen_{args.campaign}.csv")
    cols = ["name", "qc", "status", "model", "rmse", "p95", "inl", "inl_tot", "tiles",
            "tiles_tot", "rej", "rej_tot", "tile_std_dx", "tile_std_dy", "icp_extra",
            "coarse_dx", "coarse_dy", "fine_dx", "fine_dy", "rot_deg", "dist_to_ndvi_m",
            "fus_r0", "fus_rbest", "fus_ox", "fus_oy", "fus_off_m", "fus_gain", "motivos"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", delimiter=";")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.4f}".replace(".", ",") if isinstance(r.get(k), float) and not math.isnan(r[k]) else r.get(k, "")) for k in cols})

    print("\n" + "=" * 118)
    print(f"SUMMARY {args.campaign}  (sorted: reliable QC first, then smallest residual fusion misalignment)")
    print("=" * 118)
    hdr = f"{'combination':<17}{'QC':>4}{'RMSE':>8}{'P95':>8}{'inl':>6}{'tiles':>9}{'rej%':>7}{'model':>12}{'Δ vs NDVI':>11}{'fus_r0':>8}{'fus_off':>9}"
    print(hdr)
    for r in rows:
        rej = 100 * r["rej"] / r["rej_tot"] if not (isinstance(r["rej_tot"], float) and math.isnan(r["rej_tot"])) and r["rej_tot"] else NAN
        tl = f"{int(r['tiles'])}/{int(r['tiles_tot'])}" if not math.isnan(r["tiles"]) else "-"
        print(f"{r['name']:<17}{(r['qc'] or '?'):>4}{fmt(r['rmse'])}{fmt(r['p95'])}"
              f"{fmt(int(r['inl']) if not math.isnan(r['inl']) else NAN, width=6)}{tl:>9}"
              f"{fmt(rej, 0, 7)}{r['model'][:11]:>12}{fmt(r['dist_to_ndvi_m'], 2, 11)}"
              f"{fmt(r['fus_r0'])}{fmt(r['fus_off_m'], 2, 9)}")
        if r["qc"] == "NO" and r["motivos"]:
            print(f"{'':<17}-> {r['motivos'][:95]}")
        if r["status"].startswith("ERROR"):
            print(f"{'':<17}-> {r['status']}")
    print("\nΔ vs NDVI: separation (m) between the final-model translation of that combination and that of the original NDVI.")
    print("fus_r0: NDVI-RGB greenness correlation after registration (higher = better). "
          f"Unregistered: {unreg:.3f}" if not math.isnan(unreg) else "")
    print("fus_off: offset (m) that would still improve that correlation (0 = aligned fusion).")
    print(f"\nCSV: {csv_path}")


if __name__ == "__main__":
    main()