"""
Stages 18-21 — Application of the validated transformation and NDVI fusion.

Extends (does not replace) the logic of the original `fusion_raster_a_nube.py`:
- The COMPLETE reading/writing of the LAS with laspy.read()/
  las.write() is kept (not chunk_iterator), as already documented in
  the original script, to avoid the known buffer-corruption bug in
  laspy 2.7.0 when iterating over an input LAS while an output one is
  being written simultaneously.
- The correct use of rasterio's `transform` (via its inverse) to go
  from world coordinates to pixel index is kept — never a manual
  calculation of indices.
- The sentinel-value pattern for "no coverage" is kept, and a second
  quality-control extra dimension (`ndvi_qa_flag`) is ADDED (without
  breaking the existing field) that explicitly distinguishes:
    0 = real value, within the physical range [-1, 1]
    1 = no raster coverage (outside bounds or nodata neighbour)
    2 = interpolated but outside the physical range [-1, 1] (anomalous:
        it is not hidden by grouping it with the sentinel, it is counted
        and reported)

Step 1 — Coordinate transformation: the registration model
(translation/rigid/similarity/affine) fitted and validated in the
previous stages is applied to the (X, Y) coordinates of EVERY LAS point.
It is deliberately the cloud that is moved, not the TIF: this way the
native resolution of the orthomosaic is not degraded by reinterpolating
it, and the TIF is always sampled at its original resolution.

Step 2 — Sampling of the NDVI at the ALREADY corrected coordinates, as in
the original script (bilinear interpolation by default — see
`interpolation` below for the justification of this choice).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import laspy
import numpy as np
import rasterio
from scipy.ndimage import map_coordinates


FUSION_BLOCK = 5_000_000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_raster_band(tif_path: str, band_index: int = 1):
    with rasterio.open(tif_path) as src:
        arr = src.read(band_index).astype(np.float32)
        nodata = src.nodatavals[band_index - 1]
        inv_transform = ~src.transform
        crs = src.crs
    return arr, inv_transform, nodata, crs


def _sample_bilinear(raster_arr: np.ndarray, inv_transform, nodata,
                      xs: np.ndarray, ys: np.ndarray, block: int = 5_000_000):
    """Identical in spirit to the sampler of the original script: bilinear
    via map_coordinates, marking as invalid any point outside bounds or
    whose interpolation touches a nodata neighbour."""
    n = len(xs)
    values = np.empty(n, dtype=np.float32)
    valid_mask = np.empty(n, dtype=bool)

    height, width = raster_arr.shape
    valid_layer = (raster_arr != nodata).astype(np.float32) if nodata is not None else None

    for start in range(0, n, block):
        end = min(start + block, n)
        bx = xs[start:end]
        by = ys[start:end]

        cols, rows = inv_transform * (bx, by)
        coords = np.vstack([rows - 0.5, cols - 0.5])

        out_of_bounds = (cols < 0) | (cols > width) | (rows < 0) | (rows > height)

        v = map_coordinates(raster_arr, coords, order=1, mode="constant",
                             cval=np.nan, prefilter=False)

        if valid_layer is not None:
            mask_interp = map_coordinates(valid_layer, coords, order=1, mode="constant",
                                           cval=0.0, prefilter=False)
            contaminated = mask_interp < 0.999
        else:
            contaminated = np.zeros_like(out_of_bounds)

        invalid = out_of_bounds | contaminated | np.isnan(v)
        values[start:end] = np.where(invalid, np.nan, v)
        valid_mask[start:end] = ~invalid

    return values, valid_mask


def _sample_nearest(raster_arr: np.ndarray, inv_transform, nodata,
                     xs: np.ndarray, ys: np.ndarray):
    height, width = raster_arr.shape
    cols, rows = inv_transform * (xs, ys)
    col_i = np.floor(cols).astype(np.int64)
    row_i = np.floor(rows).astype(np.int64)
    out_of_bounds = (col_i < 0) | (col_i >= width) | (row_i < 0) | (row_i >= height)
    col_i_c = np.clip(col_i, 0, width - 1)
    row_i_c = np.clip(row_i, 0, height - 1)
    v = raster_arr[row_i_c, col_i_c]
    is_nodata = (v == nodata) if nodata is not None else np.zeros_like(v, dtype=bool)
    invalid = out_of_bounds | is_nodata
    values = np.where(invalid, np.nan, v).astype(np.float32)
    return values, ~invalid


def apply_transform_and_fuse(
    las_path: str,
    tif_path: str,
    out_path: str,
    fitted_model,
    qc_report,
    campo: str = "raster_value",
    banda: int = 1,
    valor_invalido: float = -9999.0,
    interpolation: str = "bilinear",
    ndvi_physical_range: tuple = (-1.0, 1.0),
    registration_metadata_extra: dict | None = None,
    bake_transform_into_xy: bool = True,
    viz_dir: str | None = None,
) -> dict:
    """Runs stages 18-21 on the COMPLETE LAS and writes out_path.

    `interpolation`: 'bilinear' (default) or 'nearest'.

    `bake_transform_into_xy` (Stage 8 of the user's specification —
    Option A vs Option B):

    - True (default): the X, Y coordinates of the output LAS are
      OVERWRITTEN with their position corrected by the registration
      (Option A: "LAS already physically aligned with the TIF"). Z stays
      exactly the same, unmodified, in all cases. This is the recommended
      option when the final LAS is going to be visualised or overlaid
      with the TIF or other layers in tools such as CloudCompare or QGIS:
      both can be directly superimposed without the user having to
      re-apply the transformation by hand in every working session. The
      price is that the coordinates are no longer bit-for-bit those that
      originally came out of the photogrammetric processing of the LAS —
      but this is completely reversible and auditable: the original input
      file is not touched (a new file is written), and the applied
      transformation (translation/rotation/scale) is recorded in full in
      the metadata VLR, so the original coordinates can always be
      reconstructed by applying the inverse if it is ever needed.
    - False (Option B): X, Y of the output LAS are left EXACTLY as in the
      input LAS; the transformation is used only "on the fly" to decide at
      which position of the TIF to look up the NDVI of each point, but is
      not reflected in the stored coordinates. It makes sense if for some
      reason you need to preserve the exact original coordinate numbering
      of the LAS (e.g. to cross it with another downstream process that
      depends on those specific coordinates), at the cost that the LAS and
      the TIF will NO longer overlap visually unless you apply the same
      transformation separately yourself.

    Justification of the default choice (Stage 19, interpolation): NDVI is
    a CONTINUOUS physical quantity on the ground (not a categorical
    class), so interpolating between neighbouring pixels is physically
    reasonable and takes advantage of the subpixel accuracy that the
    registration has managed to estimate. The drawback is that bilinear
    slightly smooths sharp edges (e.g. the exact path/vegetation edge),
    mixing in some signal from neighbouring pixels. 'nearest' is the more
    conservative alternative if you prefer to preserve exactly the
    observed pixel values without any mixing.
    """
    t0 = time.time()

    log("Loading NDVI raster...")
    raster_arr, inv_transform, nodata, tif_crs = _load_raster_band(tif_path, banda)

    log("Loading the complete LAS into memory...")
    las = laspy.read(las_path)
    n_total = len(las.points)
    log(f"LAS loaded: {n_total:,} points")

    if interpolation not in ("bilinear", "nearest"):
        raise ValueError(f"interpolation must be 'bilinear' or 'nearest', received: {interpolation!r}")
    sampler = _sample_bilinear if interpolation == "bilinear" else _sample_nearest

    # --- BLOCK-wise processing over the LAS already loaded in memory ------
    # (the LAS is still read/written whole with laspy.read()/write(),
    # without chunk_iterator; only the temporary float64 arrays are bounded
    # to `block` points instead of 378M.) We work with the raw integer X/Y
    # and the header's scale/offset, just as las.x does.
    sx, sy = las.header.scales[0], las.header.scales[1]
    ox, oy = las.header.offsets[0], las.header.offsets[1]
    X_int, Y_int = las.X, las.Y   # views for direct writing onto the points

    values = np.empty(n_total, dtype=np.float32)
    valid_mask = np.empty(n_total, dtype=bool)
    BLOCK = FUSION_BLOCK

    log(f"Applying registration transformation (Stage 18, X/Y only — Z is not touched) "
        f"and sampling NDVI ({interpolation}) in blocks of {BLOCK:,}...")
    for start in range(0, n_total, BLOCK):
        end = min(start + BLOCK, n_total)
        xb = X_int[start:end] * sx + ox
        yb = Y_int[start:end] * sy + oy
        xyc = fitted_model.apply(np.column_stack([xb, yb]))
        xc, yc = xyc[:, 0], xyc[:, 1]
        v, m = sampler(raster_arr, inv_transform, nodata, xc, yc)
        values[start:end] = v
        valid_mask[start:end] = m
        if bake_transform_into_xy:
            # same rounding as laspy's las.x setter
            X_int[start:end] = np.round((xc - ox) / sx).astype(np.int32)
            Y_int[start:end] = np.round((yc - oy) / sy).astype(np.int32)
        del xb, yb, xyc, xc, yc, v, m
    log("Blocks processed.")

    lo, hi = ndvi_physical_range
    physically_valid = valid_mask & (values >= lo) & (values <= hi)
    anomalous = valid_mask & ~physically_valid  # has coverage but outside the physical range
    no_coverage = ~valid_mask

    n_ok = int(physically_valid.sum())
    n_anom = int(anomalous.sum())
    n_nocov = int(no_coverage.sum())

    log(f"Points with valid NDVI:                {n_ok:,} ({100*n_ok/n_total:.2f}%)")
    log(f"Points with coverage but outside [-1,1] (ANOMALOUS, not hidden): "
        f"{n_anom:,} ({100*n_anom/n_total:.2f}%)")
    log(f"Points without raster coverage:        {n_nocov:,} ({100*n_nocov/n_total:.2f}%)")

    out_values = np.where(physically_valid, values, valor_invalido).astype(np.float32)
    qa_flag = np.zeros(n_total, dtype=np.uint8)
    qa_flag[no_coverage] = 1
    qa_flag[anomalous] = 2

    if viz_dir:
        import os
        from . import visualization
        log("Generating visualisations of the final fusion result...")
        # For the scatter/3D plots a random subsample is used
        # (max. 5M points): with 378M points they would be illegible and cost GB.
        # The coordinates are those STORED in the LAS (corrected if
        # bake_transform_into_xy=True, original if False), as before.
        # The histogram does use ALL the valid NDVI values.
        rng = np.random.default_rng(0)
        VIZ_MAX = 5_000_000
        if n_total > VIZ_MAX:
            sub = np.sort(rng.choice(n_total, size=VIZ_MAX, replace=False))
        else:
            sub = np.arange(n_total)
        xs_s = X_int[sub] * sx + ox
        ys_s = Y_int[sub] * sy + oy
        z_s = las.Z[sub] * las.header.scales[2] + las.header.offsets[2]
        vals_s = values[sub]
        pv_s = physically_valid[sub]
        qa_s = qa_flag[sub]
        cloud_ndvi_valid = values[physically_valid]

        tif_finite = raster_arr[np.isfinite(raster_arr)]
        if nodata is not None and np.isfinite(nodata):
            tif_finite = tif_finite[tif_finite != nodata]

        visualization.plot_ndvi_histogram_comparison(
            tif_finite, cloud_ndvi_valid,
            os.path.join(viz_dir, "13_histograma_ndvi_tif_vs_nube.png"))

        if pv_s.sum() > 0:
            visualization.plot_ndvi_vs_height(
                z_s[pv_s], vals_s[pv_s],
                os.path.join(viz_dir, "14_ndvi_vs_altura.png"))

        visualization.plot_coverage_map(
            xs_s, ys_s, qa_s,
            os.path.join(viz_dir, "15_mapa_cobertura_ndvi.png"))

        if pv_s.sum() > 0:
            visualization.plot_3d_point_cloud_ndvi(
                xs_s[pv_s], ys_s[pv_s], z_s[pv_s], vals_s[pv_s],
                os.path.join(viz_dir, "16_nube_3d_coloreada_ndvi.png"))

    if bake_transform_into_xy:
        log("Option A: the LAS X,Y have been overwritten with the position corrected by the registration "
            "(Z is NOT modified).")
    else:
        log("Option B: the output LAS X,Y are left EXACTLY as in the input; the "
            "correction has only been used to locate the NDVI of each point.")

    # The extra dimensions are NOT added with las.add_extra_dim(): that creates a
    # full copy of the points (13+ GB) while the original is still in
    # memory. Instead, a new header with the extra dims is prepared
    # and the file is written in pieces from the points already in memory
    # (nothing is read from disk while writing, so the laspy 2.7.0 bug
    # that motivated not using chunk_iterator does not apply).
    log("Preparing header with extra dimensions (raster_value + ndvi_qa_flag)...")
    import copy
    new_header = copy.deepcopy(las.header)
    existing_dims = set(las.point_format.dimension_names)
    to_add = []
    if campo not in existing_dims:
        to_add.append(laspy.ExtraBytesParams(name=campo, type=np.float32))
    if "ndvi_qa_flag" not in existing_dims:
        to_add.append(laspy.ExtraBytesParams(
            name="ndvi_qa_flag", type=np.uint8,
            description="0=ok 1=nocov 2=out_of_range"))
    if to_add:
        new_header.add_extra_dims(to_add)

    log("Recording registration + fusion metadata as a VLR...")
    metadata = {
        "campo": campo,
        "valor_centinela": valor_invalido,
        "interpolacion": interpolation,
        "coordenadas_xy_bakeadas": bake_transform_into_xy,
        "nota_coordenadas": (
            "If coordenadas_xy_bakeadas is true, the X and Y of this LAS ALREADY include the "
            "registration correction (Option A): they are ready to be overlaid "
            "directly with the TIF in CloudCompare/QGIS. If it is false (Option B), "
            "X and Y are the original ones of the input LAS, unmodified, and the NDVI "
            "was computed using the transformation only internally. Z is never "
            "modified in any case."
        ),
        "rango_fisico_ndvi": list(ndvi_physical_range),
        "n_puntos_total": n_total,
        "n_puntos_validos": n_ok,
        "n_puntos_anomalos_fuera_de_rango": n_anom,
        "n_puntos_sin_cobertura": n_nocov,
        "pct_validos": round(100 * n_ok / n_total, 4),
        "raster_fuente": tif_path,
        "banda_usada": banda,
        "fecha_generacion_utc": datetime.now(timezone.utc).isoformat(),
        "registro_geometrico": {
            "modelo": fitted_model.name,
            "dx_m": fitted_model.dx,
            "dy_m": fitted_model.dy,
            "rotacion_grados": fitted_model.rotation_deg,
            "escala": fitted_model.scale,
            "rmse_validacion_m": qc_report.rmse_val_m,
            "p95_validacion_m": qc_report.p95_val_m,
            "error_equivalente_px": qc_report.rmse_val_px,
            "n_inliers": qc_report.n_inliers,
            "registro_fiable_segun_qc": qc_report.reliable,
            "nota_precision": (
                "RMSE/P95 describe the RELATIVE accuracy TIF<->LAS, not the absolute "
                "accuracy of the georeferencing (no GNSS/RTK points are available)."
            ),
        },
        "nota": (
            f"For correct statistics, filter the points where ndvi_qa_flag != 0 "
            f"(equivalent to filtering {campo} == {valor_invalido} for the qa_flag==1 case, "
            f"but ndvi_qa_flag also distinguishes the anomalous ones, qa_flag==2)."
        ),
    }
    if registration_metadata_extra:
        metadata["registro_geometrico"].update(registration_metadata_extra)

    metadata_bytes = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    vlr = laspy.VLR(
        user_id="FUSION_RASTER",
        record_id=1,
        description="Fusion + registration metadata",
        record_data=metadata_bytes,
    )
    new_header.vlrs.append(vlr)

    log(f"Writing output LAS to: {out_path}")
    WRITE_CHUNK = FUSION_BLOCK
    with laspy.open(out_path, mode="w", header=new_header) as writer:
        for start in range(0, n_total, WRITE_CHUNK):
            end = min(start + WRITE_CHUNK, n_total)
            old = las.points[start:end]
            new = laspy.ScaleAwarePointRecord.zeros(end - start, header=new_header)
            for name in old.array.dtype.names:
                new.array[name] = old.array[name]
            new.array[campo] = out_values[start:end]
            new.array["ndvi_qa_flag"] = qa_flag[start:end]
            writer.write_points(new)

    elapsed = time.time() - t0
    log(f"Done in {elapsed:.1f}s.")

    return {
        "n_total": n_total, "n_ok": n_ok, "n_anomalous": n_anom, "n_no_coverage": n_nocov,
        "elapsed_s": elapsed,
    }
