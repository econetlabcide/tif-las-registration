#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generates SINGLE-band rasters (float32 GeoTIFF) from combinations of the
5 multispectral bands (blue, green, red, red edge, nir) of a campaign.

Each generated raster can be passed to the pipeline as --tif, just like the NDVI.
All of them keep the georeferencing of the input bands, use
nodata = -9999 and (those that need it) are rescaled to [-1, 1], so that the
rest of the pipeline (Otsu threshold, out-of-range NDVI check, etc.) does not
change.

IMPORTANT: in the pipeline, in the TIF "high value" = vegetation. The combined
indices are therefore always oriented so that high value = more vegetation
(the sign of the principal component, for example, is fixed using the NDVI).

Usage (one campaign):
  python make_band_combos.py ^
     --blue "D:\\datos\\preburn_blue.tif" ^
     --green "D:\\datos\\preburn_green.tif" ^
     --red "D:\\datos\\preburn_red.tif" ^
     --rededge "D:\\datos\\preburn_rededge.tif" ^
     --nir "D:\\datos\\preburn_nir.tif" ^
     --out-dir "D:\\datos\\combos\\preburn" --prefix pre
"""
import argparse
import os
import sys

import numpy as np
import rasterio

NODATA = -9999.0
EPS = 1e-9


# ----------------------------------------------------------------- reading --
def read_band(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        info = dict(profile=src.profile.copy(), transform=src.transform,
                    crs=src.crs, shape=arr.shape, nodata=src.nodata)
    ok = np.isfinite(arr)
    if info["nodata"] is not None:
        ok &= (arr != np.float32(info["nodata"]))
    return arr, ok, info


def check_compatible(infos):
    ref_name, ref = next(iter(infos.items()))
    for name, inf in infos.items():
        if inf["shape"] != ref["shape"]:
            sys.exit(f"ERROR: band '{name}' has size {inf['shape']} and "
                     f"'{ref_name}' {ref['shape']}. The bands must be on the "
                     f"same grid.")
        if not np.allclose(tuple(inf["transform"])[:6], tuple(ref["transform"])[:6],
                           rtol=0, atol=1e-6):
            sys.exit(f"ERROR: band '{name}' has a different georeferencing "
                     f"from '{ref_name}'.")
        if inf["crs"] != ref["crs"]:
            sys.exit(f"ERROR: band '{name}' has a different CRS from '{ref_name}'.")


# --------------------------------------------------------------- utilities ---
def nd(a, b):
    """Normalised difference (a-b)/(a+b); NaN where a+b ~ 0."""
    s = a + b
    out = (a - b) / s
    out[~(np.abs(s) > EPS)] = np.nan
    return out


def zscore(x, valid, rng):
    v = x[valid & np.isfinite(x)]
    if v.size > 500_000:
        v = rng.choice(v, 500_000, replace=False)
    mu, sd = float(np.mean(v)), float(np.std(v))
    return (x - mu) / (sd if sd > EPS else 1.0)


def to_unit(x, valid):
    """Robustly rescales to [-1, 1] (2nd-98th percentiles, with clipping)."""
    v = x[valid & np.isfinite(x)]
    p2, p98 = np.percentile(v, [2, 98])
    if p98 - p2 < EPS:
        return np.zeros_like(x)
    y = 2.0 * (x - p2) / (p98 - p2) - 1.0
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def pca_first_component(stack, valid, ref_index, rng):
    """First principal component of the (standardised) bands, with the sign
    chosen so that it correlates positively with `ref_index` (the NDVI)."""
    n_b = stack.shape[0]
    m = valid.copy()
    for k in range(n_b):
        m &= np.isfinite(stack[k])
    idx = np.flatnonzero(m.ravel())
    if idx.size == 0:
        raise RuntimeError("There are no valid pixels for the PCA.")
    sub = rng.choice(idx, min(idx.size, 500_000), replace=False)
    X = np.stack([stack[k].ravel()[sub] for k in range(n_b)], axis=1).astype(np.float64)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd < EPS] = 1.0
    Z = (X - mu) / sd
    w, V = np.linalg.eigh(np.cov(Z, rowvar=False))
    v1 = V[:, np.argmax(w)]
    explained = float(w.max() / w.sum())
    pc = np.zeros(stack.shape[1:], dtype=np.float32)
    acc = np.zeros(stack.shape[1:], dtype=np.float32)
    for k in range(n_b):
        acc += ((stack[k] - mu[k]) / sd[k]).astype(np.float32) * np.float32(v1[k])
    pc = acc
    # sign: positive correlation with the reference index
    r = ref_index.ravel()[sub]
    ok = np.isfinite(r)
    c = np.corrcoef((Z @ v1)[ok], r[ok])[0, 1]
    if c < 0:
        pc = -pc
    return pc, explained, abs(float(c))


def build_all(B, G, R, RE, N, valid, seed=0):
    rng = np.random.default_rng(seed)
    out, notes = {}, {}
    with np.errstate(all="ignore"):
        ndvi = nd(N, R)
        out["ndvi"] = ndvi
        out["gndvi"] = nd(N, G)
        out["ndre"] = nd(N, RE)
        out["rendvi"] = nd(RE, R)
        s = R + G + B
        s_ok = np.abs(s) > EPS
        g_ch = np.where(s_ok, G / np.where(s_ok, s, 1), np.nan).astype(np.float32)
        r_ch = np.where(s_ok, R / np.where(s_ok, s, 1), np.nan).astype(np.float32)
        b_ch = np.where(s_ok, B / np.where(s_ok, s, 1), np.nan).astype(np.float32)
        out["rgb_greenness"] = g_ch
        out["exg"] = 2 * g_ch - r_ch - b_ch
        out["gli"] = (2 * G - R - B) / (2 * G + R + B)
        out["ngrdi"] = nd(G, R)

        pc, expl, corr = pca_first_component(np.stack([B, G, R, RE, N]), valid, ndvi, rng)
        out["pca1"] = pc
        notes["pca1"] = f"PC1 explains {100*expl:.0f}% of the variance; |corr with NDVI|={corr:.2f}"

        zn = zscore(ndvi, valid, rng)
        zg = zscore(g_ch, valid, rng)
        zr = zscore(out["ndre"], valid, rng)
        zgn = zscore(out["gndvi"], valid, rng)
        out["blend_ndvi_rgb"] = 0.5 * zn + 0.5 * zg
        out["blend_ndvi_ndre"] = 0.5 * zn + 0.5 * zr
        out["blend_4idx"] = (zn + zgn + zr + zg) / 4.0
    return out, notes


def write_tif(path, arr, valid, info):
    prof = info["profile"].copy()
    prof.update(count=1, dtype="float32", nodata=NODATA, compress="lzw",
                BIGTIFF="IF_SAFER")
    for k in ("photometric", "blockxsize", "blockysize", "tiled", "interleave"):
        prof.pop(k, None)
    a = np.where(valid & np.isfinite(arr), arr, NODATA).astype(np.float32)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(a, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("blue", "green", "red", "rededge", "nir"):
        ap.add_argument(f"--{k}", required=True, help=f"GeoTIFF of the {k} band")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="combo",
                    help="Prefix of the output files (e.g. pre, post, rec)")
    ap.add_argument("--only", default=None,
                    help="Comma-separated list of combinations to generate")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    paths = dict(B=a.blue, G=a.green, R=a.red, RE=a.rededge, N=a.nir)
    arrs, oks, infos = {}, {}, {}
    for k, p in paths.items():
        if not os.path.isfile(p):
            sys.exit(f"ERROR: {p} does not exist")
        arrs[k], oks[k], infos[k] = read_band(p)
        print(f"  band {k:<2}: {os.path.basename(p)}  {infos[k]['shape']}")
    check_compatible(infos)

    valid = np.ones(infos["B"]["shape"], dtype=bool)
    allzero = np.ones(infos["B"]["shape"], dtype=bool)
    for k in paths:
        valid &= oks[k]
        allzero &= (arrs[k] == 0)
    valid &= ~allzero
    print(f"  valid pixels in the 5 bands: {100*valid.mean():.1f}%")

    out, notes = build_all(arrs["B"], arrs["G"], arrs["R"], arrs["RE"], arrs["N"],
                           valid, a.seed)
    wanted = [s.strip() for s in a.only.split(",")] if a.only else list(out)
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    ref = out["ndvi"]
    print()
    print(f"{'combination':<18}{'valid%':>9}{'p2':>9}{'p50':>9}{'p98':>9}{'corr NDVI':>11}")
    for name in wanted:
        if name not in out:
            print(f"  (unknown combination: {name})")
            continue
        arr = out[name]
        v = valid & np.isfinite(arr)
        if v.sum() == 0:
            print(f"  {name}: no valid pixels, skipped")
            continue
        if np.nanmax(arr[v]) > 1.0 + 1e-6 or np.nanmin(arr[v]) < -1.0 - 1e-6:
            arr = to_unit(arr, v)
        idx = np.flatnonzero((v & np.isfinite(ref)).ravel())
        sub = rng.choice(idx, min(idx.size, 200_000), replace=False)
        c = np.corrcoef(arr.ravel()[sub], ref.ravel()[sub])[0, 1]
        p2, p50, p98 = np.percentile(arr[v], [2, 50, 98])
        fn = os.path.join(a.out_dir, f"{a.prefix}_{name}.tif")
        write_tif(fn, arr, v, infos["B"])
        print(f"{name:<18}{100*v.mean():>9.1f}{p2:>9.3f}{p50:>9.3f}{p98:>9.3f}{c:>11.3f}")
        if name in notes:
            print(f"    ({notes[name]})")
    print(f"\nRasters written to: {a.out_dir}")


if __name__ == "__main__":
    main()
