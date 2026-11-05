"""
Shape filtering of binary masks (ground/path), shared between
tif_representations.py and las_representations.py.

Two modes are available:

- 'loose' (default, the one already in use): a connected component is
  considered a "path" if its bounding box is elongated (elong >=
  elongation_min_ratio) OR ITS SOLIDITY IS LOW (< 0.45). The problem with
  this criterion and its "OR": it is enough for a patch to have an
  irregular shape (low solidity) to slip in as a "path", even if it is a
  burnt-vegetation patch with a branching shape and no real relationship
  to a track. Valid for pre-burn (where it is already validated with
  RMSE=0.173 m) — the default behaviour is left untouched so as not to
  put that result at risk.

- 'strict': a component is considered a "path" only if ALL of these
  criteria are met at once (AND, not OR): minimum area, minimum length
  (major axis), solidity BELOW a maximum, and "extent" (actual area /
  bounding-box area) below a maximum. This is the logic the user already
  used and validated in their own path-extraction scripts
  (`extraer_camino_lidar.py` / `extraer_camino_tif.py`), ported here.
  Intended for scenes where the 'loose' filter lets through burn-texture
  patches (post-burn), not just genuine paths.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from skimage.measure import label, regionprops


@dataclasses.dataclass
class ShapeFilterParams:
    mode: str = "loose"                # 'loose' or 'strict'
    min_component_area_px: int = 30    # used by both modes
    elongation_min_ratio: float = 2.5  # 'loose' only
    min_length_px: float = 111.0       # 'strict' only (~10 m at 0.09 m/px by default)
    solidity_max: float = 0.5          # 'strict' only
    extent_max: float = 0.15           # 'strict' only
    fallback_if_too_empty: bool = True  # if filtering leaves <15% of the raw mask, use the raw mask


@dataclasses.dataclass
class RoadlikeFilterResult:
    mask: np.ndarray
    fallback_triggered: bool
    pct_kept_before_fallback: float


def filter_roadlike(mask: np.ndarray, params: ShapeFilterParams) -> RoadlikeFilterResult:
    labeled = label(mask)
    roadlike = np.zeros_like(mask)

    for region in regionprops(labeled):
        if params.mode == "loose":
            minr, minc, maxr, maxc = region.bbox
            h, w = maxr - minr, maxc - minc
            elong = max(h, w) / max(1, min(h, w))
            keep = (elong >= params.elongation_min_ratio) or (region.solidity < 0.45)
        elif params.mode == "strict":
            length = getattr(region, "axis_major_length", None)
            if length is None:
                length = region.major_axis_length
            keep = (
                region.area >= params.min_component_area_px
                and length >= params.min_length_px
                and region.solidity <= params.solidity_max
                and region.extent <= params.extent_max
            )
        else:
            raise ValueError(f"mode must be 'loose' or 'strict', received: {params.mode!r}")

        if keep:
            roadlike[labeled == region.label] = True

    pct_kept = 100.0 * roadlike.sum() / max(1, mask.sum())
    fallback_triggered = False
    if params.fallback_if_too_empty and roadlike.sum() < 0.15 * max(1, mask.sum()):
        fallback_triggered = True
        roadlike = mask

    return RoadlikeFilterResult(mask=roadlike, fallback_triggered=fallback_triggered,
                                 pct_kept_before_fallback=pct_kept)
