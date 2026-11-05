"""
Stage B (LAS side) — 2D structural representation of the point cloud.

HISTORY OF REDESIGNS OF THIS MODULE (so that there is a record of why it
is the way it is):

1st version: used local relief of Z. It failed because gap filling in
   low-density areas artificially fabricated "flat" patches that were not
   real -> Z was abandoned entirely (at the explicit request of the user,
   and because it also eliminated that bug at its root).

2nd version: used point density per cell (X,Y only, no Z). On the user's
   real data, the diagnostic visualisation (raw density map) showed that
   the density of this particular cloud is dominated by FLIGHT OVERLAP
   BANDS (a pattern of parallel stripes repeated across the whole plot,
   typical of photogrammetric reconstruction with drone passes),
   completely unrelated to whether there is vegetation or paths.
   Confirmed visually: the density map looks nothing like the shape of
   the NDVI paths.

3rd version (THIS ONE): uses mean RGB COLOUR per cell as the main signal
   — specifically "greenness" = G / (R+G+B). It is still information
   associated exclusively with the X,Y of each point (never Z), and the
   visual comparison with the TIF (diagnostic notebook) showed that it
   does draw a network of paths with a recognisable shape similar to that
   of the NDVI, unlike density. Density is still computed (it is cheap)
   but only as informative diagnostics in the log, no longer as a signal
   on which the registration mask depends.

As with density before, it is not blindly assumed that "low greenness"
means paths: both hypotheses are generated (low greenness as "path" /
high greenness as "path") and it is Stage C (coarse registration, in
pipeline.py) that decides empirically which one looks more like the TIF,
trying both and keeping the one with the higher confidence.
"""
from __future__ import annotations

import dataclasses

import laspy
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import (binary_opening, binary_closing, remove_small_objects,
                                 skeletonize, disk)
from skimage.measure import label, regionprops

from .grid_utils import RegGrid
from . import shape_filters


@dataclasses.dataclass
class MaskVariant:
    """One of the two ground/path mask hypotheses (low greenness or high
    greenness), with its own distance field and skeleton already computed."""
    polarity: str               # "low_greenness" or "high_greenness"
    ground_mask: np.ndarray
    ground_mask_roadlike: np.ndarray
    distance_field: np.ndarray
    skeleton: np.ndarray
    pct_ground: float


@dataclasses.dataclass
class LasStructuralRep:
    density: np.ndarray          # number of points per cell — diagnostics ONLY, not used for the mask
    has_data: np.ndarray         # bool, density > 0
    mean_rgb: np.ndarray | None  # (H,W,3) float32
    greenness: np.ndarray | None  # (H,W) float32, G/(R+G+B)
    greenness_threshold_used: float | None  # Otsu threshold on greenness
    variants: dict                # {"low_greenness": MaskVariant, "high_greenness": MaskVariant}
    used_color_fallback_to_density: bool  # True if the LAS had no RGB and density was used as a last resort


def _scatter_stats_chunked(las_path: str, grid: RegGrid, chunk_size: int = 2_000_000,
                            shift_x: float = 0.0, shift_y: float = 0.0):
    """Reads the LAS in chunks (read-only) and accumulates, EXCLUSIVELY
    from the X and Y of each point: count per cell (density,
    diagnostics) and, if present, the sum of RGB. Z is NOT read or used
    at any point in this function."""
    n_cells = grid.width * grid.height
    sum_count = np.zeros(n_cells, dtype=np.int64)
    sum_r = np.zeros(n_cells, dtype=np.float64)
    sum_g = np.zeros(n_cells, dtype=np.float64)
    sum_b = np.zeros(n_cells, dtype=np.float64)

    with laspy.open(las_path) as f:
        dims = set(f.header.point_format.dimension_names)
        has_rgb = {"red", "green", "blue"}.issubset(dims)

        for chunk in f.chunk_iterator(chunk_size):
            xs = np.asarray(chunk.x, dtype=np.float64) + shift_x
            ys = np.asarray(chunk.y, dtype=np.float64) + shift_y

            cols, rows = grid.world_to_pixel(xs, ys)
            cols = np.floor(cols).astype(np.int64)
            rows = np.floor(rows).astype(np.int64)

            inside = (cols >= 0) & (cols < grid.width) & (rows >= 0) & (rows < grid.height)
            if not np.any(inside):
                continue
            cols = cols[inside]
            rows = rows[inside]
            flat_idx = rows * grid.width + cols

            sum_count += np.bincount(flat_idx, minlength=n_cells)

            if has_rgb:
                rs = np.asarray(chunk.red, dtype=np.float64)[inside]
                gs = np.asarray(chunk.green, dtype=np.float64)[inside]
                bs = np.asarray(chunk.blue, dtype=np.float64)[inside]
                sum_r += np.bincount(flat_idx, weights=rs, minlength=n_cells)
                sum_g += np.bincount(flat_idx, weights=gs, minlength=n_cells)
                sum_b += np.bincount(flat_idx, weights=bs, minlength=n_cells)

    density = sum_count.reshape(grid.height, grid.width).astype(np.float32)
    has_data = density > 0

    mean_rgb = None
    if has_rgb:
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (sum_r / np.maximum(sum_count, 1)).reshape(grid.height, grid.width)
            g = (sum_g / np.maximum(sum_count, 1)).reshape(grid.height, grid.width)
            b = (sum_b / np.maximum(sum_count, 1)).reshape(grid.height, grid.width)
        mean_rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
        mean_rgb[~has_data] = np.nan

    return density, has_data, mean_rgb


def _make_variant(mask_clean: np.ndarray, roadlike: np.ndarray, has_data: np.ndarray,
                   polarity: str) -> MaskVariant:
    dist_in = ndi.distance_transform_edt(roadlike)
    dist_out = ndi.distance_transform_edt(~roadlike)
    distance_field = (dist_out - dist_in).astype(np.float32)
    distance_field[~has_data] = 0.0
    skel = skeletonize(roadlike)
    pct = 100.0 * mask_clean.sum() / max(1, has_data.sum())
    return MaskVariant(polarity=polarity, ground_mask=mask_clean, ground_mask_roadlike=roadlike,
                        distance_field=distance_field, skeleton=skel, pct_ground=pct)


def build_las_structural_representation(
    las_path: str,
    grid: RegGrid,
    chunk_size: int = 2_000_000,
    min_component_area_px: int = 30,
    elongation_min_ratio: float = 2.5,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    threshold_mode: str = "otsu",
    percentile: float = 15.0,
    signal: str = "greenness",
    max_half_width_m: float | None = None,
    shape_filter_mode: str = "loose",
    shape_min_length_m: float = 10.0,
    shape_solidity_max: float = 0.5,
    shape_extent_max: float = 0.15,
) -> LasStructuralRep:
    """`shift_x`/`shift_y`: shift (metres) applied to X,Y BEFORE projecting
    onto `grid` — to pre-correct with the coarse estimate (Stage C)
    before the fine matching (Stage D). Z is never read or used in this
    function.

    `signal`: 'greenness' (default, G/(R+G+B) — validated in pre-burn,
    RMSE=0.173 m) or 'warmth' (R-B — tried by the user in post-burn with
    a separate script: it still discriminates paths from BURNT scrub,
    whereas 'greenness' collapses because almost everything loses its
    greenness after the fire). DO NOT CHANGE this parameter for
    pre-burn: it already works, there is no need to modify it.

    `threshold_mode`: 'otsu' (two hypotheses: low/high signal),
    'percentile' (one hypothesis: the lowest `percentile`%), or
    'multiotsu3_middle' (3-class Otsu, the INTERMEDIATE class is used —
    intended for scenes where there are three real populations:
    burnt/dark, path, vegetation/bright — validated by the user in
    post-burn).

    `max_half_width_m`: if given (in real METRES, converted internally to
    pixels with the gsd of `grid`), in addition to the shape filter a
    THICKNESS filter by distance transform is applied (discards wide
    patches, even if they are attached to a real path) — a technique from
    the user's path-extraction script, shown to be effective in
    post-burn. None (default) disables it, as before.

    `shape_filter_mode`: 'loose' (default, historical filter) or 'strict'
    (area + length + solidity + extent, ALL at once — the logic the user
    validated in their own script). 'loose' is kept as the default so as
    not to alter the result already validated in pre-burn.
    """
    density, has_data, mean_rgb = _scatter_stats_chunked(las_path, grid, chunk_size,
                                                           shift_x=shift_x, shift_y=shift_y)

    if has_data.sum() < 100:
        raise RuntimeError(
            "Too few cells of the registration grid contain LAS points "
            "(check bounds/gsd/pad of the shared grid).")

    if signal not in ("greenness", "warmth"):
        raise ValueError(f"signal must be 'greenness' or 'warmth', received: {signal!r}")
    if threshold_mode not in ("otsu", "percentile", "multiotsu3_middle"):
        raise ValueError(f"threshold_mode must be 'otsu', 'percentile' or 'multiotsu3_middle', "
                          f"received: {threshold_mode!r}")

    used_color_fallback_to_density = False
    greenness = None
    greenness_thr = None

    if mean_rgb is not None:
        r, g, b = mean_rgb[..., 0], mean_rgb[..., 1], mean_rgb[..., 2]
        if signal == "greenness":
            total = r + g + b
            with np.errstate(invalid="ignore", divide="ignore"):
                greenness = np.where(total > 0, g / np.where(total == 0, np.nan, total), np.nan)
        else:  # warmth
            greenness = r - b
        valid_greenness = greenness[has_data & ~np.isnan(greenness)]
        if valid_greenness.size < 100:
            mean_rgb = None  # RGB present but degenerate: force fallback

    def _thresholds_and_masks(vals_valid, vals_full, valid_where):
        if threshold_mode == "otsu":
            thr = float(threshold_otsu(vals_valid))
            low_mask = valid_where & (vals_full <= thr)
            high_mask = valid_where & (vals_full > thr)
            return thr, [("low", low_mask), ("high", high_mask)]
        elif threshold_mode == "percentile":
            thr = float(np.percentile(vals_valid, percentile))
            low_mask = valid_where & (vals_full <= thr)
            return thr, [(f"low_p{percentile:g}", low_mask)]
        else:  # multiotsu3_middle
            from skimage.filters import threshold_multiotsu
            cortes = threshold_multiotsu(vals_valid, classes=3)
            mid_mask = valid_where & (vals_full >= cortes[0]) & (vals_full < cortes[1])
            return float(cortes[0]), [("multiotsu3_middle", mid_mask)]

    if mean_rgb is not None:
        signal_valid = has_data & ~np.isnan(greenness)
        greenness_thr, raw_pairs = _thresholds_and_masks(valid_greenness, greenness, signal_valid)
        prefix = f"{signal}_"
        variant_pairs = [(prefix + name, mask) for name, mask in raw_pairs]
    else:
        used_color_fallback_to_density = True
        log_density = np.log1p(density)
        valid_log_density = log_density[has_data]
        greenness_thr, raw_pairs = _thresholds_and_masks(valid_log_density, log_density, has_data)
        variant_pairs = [(f"density_FALLBACK_{name}", mask) for name, mask in raw_pairs]

    variants = {}
    for polarity, raw_mask in variant_pairs:
        if max_half_width_m is not None:
            max_half_width_px_local = max_half_width_m / grid.gsd
            dist = ndi.distance_transform_edt(raw_mask)
            raw_mask = (dist <= max_half_width_px_local) & raw_mask

        mask_clean = binary_opening(raw_mask, disk(1))
        mask_clean = binary_closing(mask_clean, disk(2))
        mask_clean = remove_small_objects(mask_clean, min_size=min_component_area_px)

        shape_params = shape_filters.ShapeFilterParams(
            mode=shape_filter_mode,
            min_component_area_px=min_component_area_px,
            elongation_min_ratio=elongation_min_ratio,
            min_length_px=shape_min_length_m / grid.gsd,
            solidity_max=shape_solidity_max,
            extent_max=shape_extent_max,
        )
        roadlike_result = shape_filters.filter_roadlike(mask_clean, shape_params)
        roadlike = roadlike_result.mask
        if roadlike_result.fallback_triggered:
            print(f"  WARNING (LAS '{polarity}', '{shape_filter_mode}' filter): the shape "
                  f"filter left only {roadlike_result.pct_kept_before_fallback:.2f}% of the "
                  f"raw mask (<15%) — it has been reverted ENTIRELY to the unfiltered mask. "
                  f"The shape filter is NOT being applied here in practice; relax "
                  f"--shape-min-length-m/--shape-solidity-max/--shape-extent-max if you want "
                  f"it to take effect.")
        variants[polarity] = _make_variant(mask_clean, roadlike, has_data, polarity)

    return LasStructuralRep(
        density=density, has_data=has_data, mean_rgb=mean_rgb, greenness=greenness,
        greenness_threshold_used=greenness_thr, variants=variants,
        used_color_fallback_to_density=used_color_fallback_to_density,
    )
