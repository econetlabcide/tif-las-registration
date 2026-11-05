"""
Stage B (TIF side) — Structural representation of the orthomosaic.

IMPORTANT — why this is NOT "using NDVI as alignment evidence" in the
problematic sense that we want to avoid:

The TIF we have is single-band NDVI: there is no independent RGB
orthophoto available. It is the only image that exists of the TIF, so
technically any mask derived from the TIF comes from those values. What
we avoid is NOT "touching the NDVI array", but two specific errors:

1. Using NDVI to decide the geometric correspondence in vegetation areas
   (canopies), where the orthomosaic suffers relief displacement: the
   canopy is projected laterally shifted from where it is in 3D because
   the projection surface of the orthomosaic does not exactly match the
   real height of the canopy. If we registered using "high NDVI / low
   NDVI" patterns in canopy areas, we would be fitting the transformation
   to match a projection artefact, not the real geometry of the terrain.
2. Comparing continuous NDVI VALUES against something (intensity
   correlation), which would introduce a circular bias: "aligning where
   the NDVI looks most alike" is not the same as "aligning where the
   terrain coincides".

What we DO: we use NDVI only to segment a BINARY mask of "surface
without tall vegetation" (paths, clearings, bare ground). These pixels
are, by definition, at ground level — there is no canopy above that can
be displaced by relief, so the projection error there is minimal
(limited to the accuracy of the photogrammetric triangulation itself,
not to the relief of the vegetation). Afterwards we do NOT compare NDVI
values with each other: we compare the geometric SHAPE (skeleton/edges)
of that mask against a "ground-level surface" mask derived from the LAS
in a completely independent way (local relative height, relief.py /
las_representations.py section), which does not use NDVI at all. The
final transformation is fitted on SHAPE correspondences between two
independent sources, not on similarity of spectral values.

If at some point a real RGB orthophoto (not derived from NDVI) becomes
available, it is strongly recommended to use it instead for this stage:
it would be strictly better because it would remove any dependency,
even an indirect one, on NDVI itself. See README.md.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import (binary_opening, binary_closing, remove_small_objects,
                                 skeletonize, disk)
from skimage.measure import label, regionprops

from .grid_utils import RegGrid
from . import shape_filters


@dataclasses.dataclass
class TifStructuralRep:
    ndvi: np.ndarray            # NDVI resampled onto the grid (NaN where nodata)
    valid: np.ndarray           # bool: there is TIF data at that grid pixel
    ground_mask: np.ndarray     # bool: classified as "ground without tall vegetation"
    ground_mask_roadlike: np.ndarray  # subset of the previous one, filtered to elongated shapes
    distance_field: np.ndarray  # float32, used as a "textured" image for feature matching
    skeleton: np.ndarray        # bool, 1px skeleton of ground_mask_roadlike
    threshold_used: float
    pct_ground: float


def _resample_band_to_grid(tif_path: str, grid: RegGrid, band: int = 1):
    with rasterio.open(tif_path) as src:
        nodata = src.nodatavals[band - 1] if src.nodatavals else None
        dst = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, band),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=nodata,
            dst_transform=grid.transform,
            dst_crs=src.crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    return dst


def build_tif_structural_representation(
    tif_path: str,
    grid: RegGrid,
    band: int = 1,
    min_component_area_px: int = 30,
    elongation_min_ratio: float = 2.5,
    threshold_mode: str = "otsu",
    percentile: float = 15.0,
    max_half_width_m=None,
    shape_filter_mode: str = "loose",
    shape_min_length_m: float = 10.0,
    shape_solidity_max: float = 0.5,
    shape_extent_max: float = 0.15,
) -> TifStructuralRep:
    """`threshold_mode`: 'otsu' (default), 'percentile', or
    'multiotsu3_middle'.

    Otsu separates the NDVI distribution into its two main modes -- it
    works well in pre-burn (the "ground/path" mode vs the "dense
    vegetation" mode), but in post-burn scenes the two dominant modes
    become "burnt" vs "not burnt" (confirmed visually with the diagnostic
    notebook: Otsu marked ~65-90% of the scene as "ground/path", which
    was actually the whole burnt surface, not paths). 'percentile' keeps
    only the lowest `percentile`% of NDVI of the WHOLE scene.
    'multiotsu3_middle' separates THREE groups (burnt/dark, path,
    vegetation/bright) and keeps the intermediate one -- more robust than
    'percentile' when there really are three populations in the scene,
    validated in post-burn by the user with a separate script for the LAS
    side (see las_representations.py). The value that works well is
    specific to each scene: explore with the diagnostic notebook before
    fixing it.

    `max_half_width_m`: additional thickness filter (distance transform,
    in real METRES, converted internally to pixels with the gsd of
    `grid`) that discards wide patches even if they are attached to a
    real path. None (default) disables it, as before.

    `shape_filter_mode`: 'loose' (default, the historical filter:
    elongation OR low solidity) or 'strict' (area + length + solidity +
    extent, ALL at once — the logic the user validated in their own
    path-extraction script, more demanding and intended to discard
    burn-texture patches that 'loose' let through). 'loose' is kept as
    the default so as not to alter the result already validated in
    pre-burn.
    """
    ndvi = _resample_band_to_grid(tif_path, grid, band=band)
    valid = ~np.isnan(ndvi)

    if valid.sum() < 100:
        raise RuntimeError(
            "Too few valid TIF pixels fall inside the registration grid "
            "(possible lack of real overlap, or a wrongly sized grid).")

    vals = ndvi[valid]
    if threshold_mode == "otsu":
        thr = float(threshold_otsu(vals))
        ground_mask = valid & (ndvi <= thr)
    elif threshold_mode == "percentile":
        thr = float(np.percentile(vals, percentile))
        ground_mask = valid & (ndvi <= thr)
    elif threshold_mode == "multiotsu3_middle":
        from skimage.filters import threshold_multiotsu
        cortes = threshold_multiotsu(vals, classes=3)
        thr = float(cortes[0])
        ground_mask = valid & (ndvi >= cortes[0]) & (ndvi < cortes[1])
    else:
        raise ValueError(f"threshold_mode must be 'otsu', 'percentile' or 'multiotsu3_middle', "
                          f"received: {threshold_mode!r}")

    if max_half_width_m is not None:
        max_half_width_px_local = max_half_width_m / grid.gsd
        dist = ndi.distance_transform_edt(ground_mask)
        ground_mask = (dist <= max_half_width_px_local) & ground_mask

    # Morphological cleaning: remove single-pixel noise, close small gaps
    # (e.g. a shadow that briefly cuts a path).
    ground_mask_clean = binary_opening(ground_mask, disk(1))
    ground_mask_clean = binary_closing(ground_mask_clean, disk(2))
    ground_mask_clean = remove_small_objects(ground_mask_clean, min_size=min_component_area_px)

    # "Roadlike" filtering: we keep components that look like real paths,
    # according to the chosen mode (see docstring and shape_filters.py).
    shape_params = shape_filters.ShapeFilterParams(
        mode=shape_filter_mode,
        min_component_area_px=min_component_area_px,
        elongation_min_ratio=elongation_min_ratio,
        min_length_px=shape_min_length_m / grid.gsd,
        solidity_max=shape_solidity_max,
        extent_max=shape_extent_max,
    )
    roadlike_result = shape_filters.filter_roadlike(ground_mask_clean, shape_params)
    roadlike = roadlike_result.mask
    if roadlike_result.fallback_triggered:
        print(f"  WARNING (TIF, '{shape_filter_mode}' filter): the shape filter left only "
              f"{roadlike_result.pct_kept_before_fallback:.2f}% of the raw mask (<15%) — "
              f"it has been reverted ENTIRELY to the unfiltered mask, so as not to be left with "
              f"almost nothing. This means that, in practice, the shape filter is NOT being "
              f"applied here; if this is not what you want, relax the criteria "
              f"(--shape-min-length-m, --shape-solidity-max, --shape-extent-max) or disable "
              f"the fallback.")

    # Distance transform of the mask (and of its complement) added with
    # sign: gives a smooth image of the "hill at the edges of the path,
    # valley in the centre" kind that serves as a textured image for
    # ORB/AKAZE, much better than matching directly on a binary mask
    # (which has hardly any real corners/gradients that a keypoint
    # detector could anchor on repeatably).
    dist_in = ndi.distance_transform_edt(roadlike)
    dist_out = ndi.distance_transform_edt(~roadlike)
    distance_field = (dist_out - dist_in).astype(np.float32)
    distance_field[~valid] = 0.0

    skel = skeletonize(roadlike)

    return TifStructuralRep(
        ndvi=ndvi,
        valid=valid,
        ground_mask=ground_mask_clean,
        ground_mask_roadlike=roadlike,
        distance_field=distance_field,
        skeleton=skel,
        threshold_used=thr,
        pct_ground=100.0 * ground_mask_clean.sum() / valid.sum(),
    )
