# -*- coding: utf-8 -*-
"""
Adds to the already fused LAS (registered with the NDVI) the value of the
multispectral bands (blue, green, red, red edge, nir) as extra dimensions.

IDEA: the registration is computed with the NDVI, as always. Once the output LAS
has its X,Y coordinates corrected (the pipeline's default mode, 'bake'), each band
of the orthomosaic is sampled at THAT already corrected position. This way the 5
bands inherit exactly the same registration as the NDVI, without registering
anything again.

Dimensions that are written (float32; NaN where the band has no data):
    ms_blue, ms_green, ms_red, ms_rededge, ms_nir
(they are called 'ms_*' so as not to clash with the LAS RGB dimensions 'red', 'green', 'blue').

Use as a standalone module, on an already fused LAS:
  python -m tif_las_registration.band_fusion --las "<fusion.las>" ^
      --blue "<blue.tif>" --green "<green.tif>" --red "<red.tif>" ^
      --rededge "<red edge.tif>" --nir "<nir.tif>" ^
      --ndvi-tif "<ndvi.tif>" --out "<fusion_5bandas.las>"
Without --out the input LAS is replaced (it is first written to a temporary file).
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

import numpy as np

BAND_FIELDS = {
    "blue": "ms_blue",
    "green": "ms_green",
    "red": "ms_red",
    "rededge": "ms_rededge",
    "nir": "ms_nir",
}
_DESCRIPTIONS = {
    "ms_blue": "Blue band of the multispectral orthomosaic",
    "ms_green": "Green band of the multispectral orthomosaic",
    "ms_red": "Red band of the multispectral orthomosaic",
    "ms_rededge": "Red edge band of the multispectral orthomosaic",
    "ms_nir": "NIR band of the multispectral orthomosaic",
}


# ------------------------------------------------------------------ sampling --
def sample_band_at_points(path: str, x: np.ndarray, y: np.ndarray,
                          interpolation: str = "bilinear",
                          valor_invalido: float | None = -9999.0,
                          chunk: int = 2_000_000) -> np.ndarray:
    """Value of a band (GeoTIFF) at the positions (x, y) in map coordinates.

    - 'bilinear': interpolates with the 4 neighbouring pixels, ignoring those without data
      (normalised by the weight of the valid pixels; if less than half of the weight is
      valid, the result is NaN). This prevents the edge of the mosaic from contaminating the value.
    - 'nearest' (or any other value): nearest pixel.
    Returns float32 with NaN where there is no data.
    """
    import rasterio
    from scipy.ndimage import map_coordinates

    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nodata = src.nodata
        tr = src.transform
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != np.float32(nodata)
    if valor_invalido is not None:
        valid &= arr != np.float32(valor_invalido)
    inv = ~tr
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float32)
    h, w = arr.shape

    if interpolation == "bilinear":
        vals = np.where(valid, arr, 0.0).astype(np.float32)
        wts = valid.astype(np.float32)
        for s in range(0, n, chunk):
            xs, ys = x[s:s + chunk], y[s:s + chunk]
            col = inv.a * xs + inv.b * ys + inv.c - 0.5
            row = inv.d * xs + inv.e * ys + inv.f - 0.5
            coords = [row, col]
            num = map_coordinates(vals, coords, order=1, mode="constant", cval=0.0)
            den = map_coordinates(wts, coords, order=1, mode="constant", cval=0.0)
            ok = den >= 0.5
            res = np.full(len(xs), np.nan, dtype=np.float32)
            res[ok] = (num[ok] / den[ok]).astype(np.float32)
            out[s:s + chunk] = res
        del vals, wts
    else:
        for s in range(0, n, chunk):
            xs, ys = x[s:s + chunk], y[s:s + chunk]
            col = np.floor(inv.a * xs + inv.b * ys + inv.c).astype(np.int64)
            row = np.floor(inv.d * xs + inv.e * ys + inv.f).astype(np.int64)
            inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
            res = np.full(len(xs), np.nan, dtype=np.float32)
            rr, cc = row[inside], col[inside]
            v = arr[rr, cc]
            v[~valid[rr, cc]] = np.nan
            res[inside] = v
            out[s:s + chunk] = res
    del arr, valid
    return out


def _grid_info(path: str):
    import rasterio
    with rasterio.open(path) as src:
        return src.shape, tuple(src.transform)[:6], src.crs


def _same_grid(a, b) -> bool:
    return (a[0] == b[0] and np.allclose(a[1], b[1], rtol=0, atol=1e-6)
            and (a[2] == b[2]))


# ------------------------------------------------------------- LAS writing --
def add_bands_to_las(las_path: str, bands: dict, out_path: str | None = None,
                     interpolation: str = "bilinear",
                     valor_invalido: float | None = -9999.0,
                     ref_tif: str | None = None, ndvi_field: str = "raster_value",
                     chunk_points: int = 2_000_000, verbose: bool = True) -> dict:
    """Adds the indicated bands to the LAS.

    bands: {"blue": path, "green": path, "red": path, "rededge": path, "nir": path}
           (only a subset can be passed).
    out_path: output LAS. If None, `las_path` is replaced (writing first to a
              temporary file; the original is not lost if something fails).
    ref_tif: GeoTIFF of the NDVI used in the registration; it is only used to check that the
             bands are on the same grid.
    ndvi_field: name of the dimension where the pipeline stored the NDVI. If it exists and the
                nir and red bands are present, (nir-red)/(nir+red) is computed at each point and
                compared with that NDVI as a coherence check.
    """
    import laspy

    unknown = [k for k in bands if k not in BAND_FIELDS]
    if unknown:
        raise ValueError(f"Unknown bands: {unknown}. Valid: {list(BAND_FIELDS)}")
    if not bands:
        raise ValueError("No band was specified.")
    for k, p in bands.items():
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Band '{k}' does not exist: {p}")

    def log(*a):
        if verbose:
            print(*a, flush=True)

    inplace = out_path is None or os.path.abspath(out_path) == os.path.abspath(las_path)
    final_path = las_path if inplace else out_path
    tmp_path = final_path + ".tmp_bandas.las" if inplace else final_path

    # --- grid check ---
    grids = {k: _grid_info(p) for k, p in bands.items()}
    ref_grid = _grid_info(ref_tif) if ref_tif and os.path.isfile(ref_tif) else None
    first = next(iter(grids.values()))
    for k, g in grids.items():
        if not _same_grid(g, first):
            log(f"  WARNING: band '{k}' does not have the same grid as the other bands; "
                f"it is sampled anyway by map coordinates.")
    if ref_grid is not None:
        same = _same_grid(first, ref_grid)
        log(f"  Band grid = NDVI grid: {'yes' if same else 'NO'}"
            + ("" if same else " (sampled by map coordinates; if both are properly "
                               "georeferenced the result is correct)"))

    # --- pass 1: coordinates (and fused NDVI, if present) ---
    with laspy.open(las_path) as reader:
        n = reader.header.point_count
        dim_names = list(reader.header.point_format.dimension_names)
        has_ndvi = ndvi_field in dim_names
        x = np.empty(n, dtype=np.float64)
        y = np.empty(n, dtype=np.float64)
        ndvi_las = np.empty(n, dtype=np.float32) if has_ndvi else None
        pos = 0
        for pts in reader.chunk_iterator(chunk_points):
            m = len(pts)
            x[pos:pos + m] = np.asarray(pts.x)
            y[pos:pos + m] = np.asarray(pts.y)
            if has_ndvi:
                ndvi_las[pos:pos + m] = np.asarray(pts[ndvi_field], dtype=np.float32)
            pos += m
    log(f"  LAS: {n:,} points; NDVI dimension '{ndvi_field}': "
        f"{'found' if has_ndvi else 'not found (check skipped)'}")

    # --- sampling of each band ---
    values = {}
    for k, p in bands.items():
        log(f"  Sampling band '{k}' ({os.path.basename(p)}) ...")
        values[k] = sample_band_at_points(p, x, y, interpolation=interpolation,
                                          valor_invalido=valor_invalido)
    # Points with all bands at zero = outside the mosaic (edge with nodata=0)
    if len(values) > 1:
        allzero = np.ones(n, dtype=bool)
        for v in values.values():
            allzero &= (v == 0) | ~np.isfinite(v)
        if allzero.any():
            for v in values.values():
                v[allzero] = np.nan
            log(f"  {int(allzero.sum()):,} points with all bands at 0: left without data.")

    stats = {"n_points": int(n), "bands": {}, "ndvi_check_r": None}
    for k, v in values.items():
        pct = 100.0 * float(np.isfinite(v).mean())
        stats["bands"][k] = pct
        log(f"    {BAND_FIELDS[k]:<11} with data at {pct:5.1f}% of the points")

    # --- coherence check against the fused NDVI ---
    if has_ndvi and "nir" in values and "red" in values:
        nir, red = values["nir"], values["red"]
        with np.errstate(all="ignore"):
            nd = (nir - red) / (nir + red)
        ok = np.isfinite(nd) & np.isfinite(ndvi_las) & (np.abs(ndvi_las) <= 1.0)
        if ok.sum() > 1000:
            idx = np.flatnonzero(ok)
            if len(idx) > 500_000:
                idx = np.random.default_rng(0).choice(idx, 500_000, replace=False)
            a, b = nd[idx], ndvi_las[idx]
            if a.std() > 1e-9 and b.std() > 1e-9:
                r = float(np.corrcoef(a, b)[0, 1])
                mad = float(np.median(np.abs(a - b)))
                stats["ndvi_check_r"] = r
                log(f"  Check: (nir-red)/(nir+red) against the fused NDVI: "
                    f"r = {r:.4f}, median difference = {mad:.4f}")
                if r < 0.9:
                    log("  WARNING: the correlation is low. Check that the bands are from the "
                        "same campaign as the NDVI and that the LAS has the corrected X,Y "
                        "coordinates (--keep-original-xy was not used).")
    del ndvi_las

    # --- pass 2: rewrite the LAS with the new dimensions ---
    with laspy.open(las_path) as reader:
        header = copy.deepcopy(reader.header)
        existing = set(header.point_format.dimension_names)
        new_params = [laspy.ExtraBytesParams(name=BAND_FIELDS[k], type=np.float32,
                                             description=_DESCRIPTIONS[BAND_FIELDS[k]][:31])
                      for k in bands if BAND_FIELDS[k] not in existing]
        if new_params:
            header.add_extra_dims(new_params)
        with laspy.open(tmp_path, mode="w", header=header) as writer:
            pos = 0
            for pts in reader.chunk_iterator(chunk_points):
                m = len(pts)
                rec = laspy.PackedPointRecord.zeros(m, header.point_format)
                src_names = pts.array.dtype.names
                for name in rec.array.dtype.names:
                    if name in src_names:
                        rec.array[name] = pts.array[name]
                for k in bands:
                    rec[BAND_FIELDS[k]] = values[k][pos:pos + m]
                writer.write_points(rec)
                pos += m
    if inplace:
        os.replace(tmp_path, final_path)
    log(f"  LAS with bands written to: {final_path}")
    stats["out_path"] = final_path
    return stats


# ------------------------------------------------------------------- console --
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--las", required=True, help="Already fused LAS (pipeline output)")
    ap.add_argument("--out", default=None, help="Output LAS (by default it replaces the input)")
    for k in BAND_FIELDS:
        ap.add_argument(f"--{k}", default=None, help=f"GeoTIFF of the {k} band")
    ap.add_argument("--ndvi-tif", default=None,
                    help="NDVI used in the registration (only to check the grid)")
    ap.add_argument("--ndvi-field", default="raster_value")
    ap.add_argument("--interpolation", default="bilinear", choices=["bilinear", "nearest"])
    ap.add_argument("--nodata", type=float, default=-9999.0)
    a = ap.parse_args(argv)
    bands = {k: getattr(a, k) for k in BAND_FIELDS if getattr(a, k)}
    if not bands:
        sys.exit("Specify at least one band (--blue, --green, --red, --rededge, --nir).")
    add_bands_to_las(a.las, bands, out_path=a.out, interpolation=a.interpolation,
                     valor_invalido=a.nodata, ref_tif=a.ndvi_tif, ndvi_field=a.ndvi_field)


if __name__ == "__main__":
    main()
