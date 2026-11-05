"""
Stages D and E — Fine registration by tiles and spatial consistency.

Both structural representations (TIF and LAS) have been built on the SAME
shared grid at fine resolution (see pipeline.py), with the LAS already
pre-shifted by the coarse estimate of Stage C. This means that a keypoint
at pixel position (col, row) of the TIF image and a keypoint at the same
pixel position of the LAS image represent, if the registration were
perfect, the same point on the ground.

The overlap region is divided into a grid of independent tiles (Stage E)
and feature matching (ORB/AKAZE + RANSAC) is done PER TILE, not globally,
precisely so that it can then be analysed whether the residual shift is
consistent across the whole plot (-> a global rigid/affine transformation
is justified) or varies from one area to another (-> possible local
deformation, do not correct with a single global model without further
analysis).

Matching is done on the "distance fields" (Stage B), NOT on NDVI or on raw
RGB: these are images derived from the SHAPE of the ground/path masks of
each source, generated independently. This is what avoids the circularity
of using NDVI itself (or spectral similarity) as the matching criterion.
"""
from __future__ import annotations

import dataclasses
from typing import List, Optional

import cv2
import numpy as np

from .grid_utils import RegGrid


@dataclasses.dataclass
class TileCorrespondences:
    tile_row: int
    tile_col: int
    tile_bounds_px: tuple  # (row0,row1,col0,col1) on the shared fine grid
    n_keypoints_tif: int
    n_keypoints_las: int
    n_matches_raw: int
    n_inliers: int
    xy_tif: np.ndarray     # (N,2) world, TIF space
    xy_las_raw: np.ndarray  # (N,2) world, ORIGINAL LAS coordinates (without the pre-shift)
    inlier_mask: np.ndarray  # (N,) bool, after RANSAC of an indicative local homography/affine


def _to_uint8(img: np.ndarray) -> np.ndarray:
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        return np.zeros(img.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((img - lo) / (hi - lo), 0, 1)
    out = np.nan_to_num(out, nan=0.0)
    return (out * 255).astype(np.uint8)


_HAS_AKAZE = hasattr(cv2, "AKAZE_create")
if not _HAS_AKAZE:
    print("WARNING (feature_matching): this OpenCV build does not have AKAZE_create "
          "(cv2.__version__="
          + getattr(cv2, "__version__", "unknown") +
          "). ORB will be used automatically instead in all tiles.")


def _make_detector(detector_name: str, akaze_threshold: float = 0.001):
    if detector_name == "akaze" and _HAS_AKAZE:
        return cv2.AKAZE_create(threshold=akaze_threshold)
    return cv2.ORB_create(nfeatures=6000, fastThreshold=10, edgeThreshold=15)


def _detect_and_match(img_a: np.ndarray, img_b: np.ndarray, detector_name: str = "akaze",
                       min_keypoints: int = 15):
    """Detects and matches, with progressively more sensitive retries if
    either of the two images produces too few keypoints. "Distance field"
    images can be very smooth in areas with simple, barely winding paths,
    and an overly strict detector threshold runs out of corners to anchor
    on; instead of simply failing that tile, it is retried with lower
    thresholds before giving it up.

    If the available OpenCV build does not have AKAZE (some conda builds
    ship without it), ORB is used automatically without the pipeline
    crashing.
    """
    if detector_name == "akaze" and not _HAS_AKAZE:
        detector_name = "orb"

    thresholds_to_try = [0.001, 0.0003, 0.00008] if detector_name == "akaze" else [None]

    kp_a, des_a, kp_b, des_b = [], None, [], None
    for thr in thresholds_to_try:
        detector = _make_detector(detector_name, akaze_threshold=thr) if thr is not None \
            else _make_detector(detector_name)
        kp_a, des_a = detector.detectAndCompute(img_a, None)
        kp_b, des_b = detector.detectAndCompute(img_b, None)
        if des_a is not None and des_b is not None and len(kp_a) >= min_keypoints \
                and len(kp_b) >= min_keypoints:
            break

    if des_a is None or des_b is None or len(kp_a) < 4 or len(kp_b) < 4:
        return kp_a or [], kp_b or [], []

    if des_a.dtype != np.uint8:
        norm = cv2.NORM_L2
    else:
        norm = cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm)
    raw_matches = bf.knnMatch(des_a, des_b, k=2)

    good = []
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return kp_a, kp_b, good


def match_tile(tif_field: np.ndarray, las_field: np.ndarray,
                tile_row: int, tile_col: int, row0: int, row1: int, col0: int, col1: int,
                grid: RegGrid, coarse_dx: float, coarse_dy: float,
                ransac_thresh_px: float, detector_name: str = "akaze") -> Optional[TileCorrespondences]:
    tif_crop = tif_field[row0:row1, col0:col1]
    las_crop = las_field[row0:row1, col0:col1]

    if tif_crop.size == 0 or las_crop.size == 0:
        return None
    if not np.isfinite(tif_crop).any() or not np.isfinite(las_crop).any():
        return None

    img_a = _to_uint8(tif_crop)
    img_b = _to_uint8(las_crop)

    kp_a, kp_b, good = _detect_and_match(img_a, img_b, detector_name)
    if len(good) < 4:
        return TileCorrespondences(
            tile_row=tile_row, tile_col=tile_col, tile_bounds_px=(row0, row1, col0, col1),
            n_keypoints_tif=len(kp_a), n_keypoints_las=len(kp_b), n_matches_raw=len(good),
            n_inliers=0, xy_tif=np.zeros((0, 2)), xy_las_raw=np.zeros((0, 2)),
            inlier_mask=np.zeros((0,), dtype=bool))

    pts_a = np.array([kp_a[m.queryIdx].pt for m in good], dtype=np.float64)  # (col,row) in tile
    pts_b = np.array([kp_b[m.trainIdx].pt for m in good], dtype=np.float64)

    # Local RANSAC (partial affine: rotation+scale+translation) only to
    # discard absurd matches within the tile; the final model that is
    # actually used to transform the LAS is fitted later, globally, on the
    # combined set of correspondences from ALL the tiles (model_fitting.py)
    # — this local RANSAC is a first per-tile quality filter, not the
    # final result.
    if len(good) >= 4:
        M, inlier_mask_cv = cv2.estimateAffinePartial2D(
            pts_b, pts_a, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh_px,
            maxIters=5000, confidence=0.995)
        if inlier_mask_cv is None:
            inlier_mask = np.zeros((len(good),), dtype=bool)
        else:
            inlier_mask = inlier_mask_cv.ravel().astype(bool)
    else:
        inlier_mask = np.zeros((len(good),), dtype=bool)

    # Convert (col,row) within the tile -> (col,row) on the full fine
    # grid -> world coordinates, using the SAME shared transform for both
    # images (that is why they are directly comparable).
    full_col_a = pts_a[:, 0] + col0
    full_row_a = pts_a[:, 1] + row0
    full_col_b = pts_b[:, 0] + col0
    full_row_b = pts_b[:, 1] + row0

    x_tif, y_tif = grid.pixel_to_world(full_col_a, full_row_a)
    x_las_shift, y_las_shift = grid.pixel_to_world(full_col_b, full_row_b)

    # Undo the coarse pre-shift to recover ORIGINAL LAS coordinates: the
    # final model is fitted on raw coordinates, not on already corrected
    # ones, so that the result is a single clean transformation applicable
    # directly to the LAS points without having to remember to compose
    # two steps.
    x_las_raw = x_las_shift - coarse_dx
    y_las_raw = y_las_shift - coarse_dy

    xy_tif = np.stack([x_tif, y_tif], axis=1)
    xy_las_raw = np.stack([x_las_raw, y_las_raw], axis=1)

    return TileCorrespondences(
        tile_row=tile_row, tile_col=tile_col, tile_bounds_px=(row0, row1, col0, col1),
        n_keypoints_tif=len(kp_a), n_keypoints_las=len(kp_b), n_matches_raw=len(good),
        n_inliers=int(inlier_mask.sum()), xy_tif=xy_tif, xy_las_raw=xy_las_raw,
        inlier_mask=inlier_mask,
    )


def match_all_tiles(tif_field: np.ndarray, las_field: np.ndarray, grid: RegGrid,
                     coarse_dx: float, coarse_dy: float,
                     n_tiles_x: int = 4, n_tiles_y: int = 4,
                     tile_overlap_px: int = 40,
                     ransac_thresh_px: float = 3.0,
                     detector_name: str = "akaze") -> List[TileCorrespondences]:
    h, w = grid.height, grid.width
    row_edges = np.linspace(0, h, n_tiles_y + 1, dtype=int)
    col_edges = np.linspace(0, w, n_tiles_x + 1, dtype=int)

    results = []
    for ti in range(n_tiles_y):
        for tj in range(n_tiles_x):
            row0 = max(0, row_edges[ti] - tile_overlap_px)
            row1 = min(h, row_edges[ti + 1] + tile_overlap_px)
            col0 = max(0, col_edges[tj] - tile_overlap_px)
            col1 = min(w, col_edges[tj + 1] + tile_overlap_px)
            res = match_tile(tif_field, las_field, ti, tj, row0, row1, col0, col1,
                              grid, coarse_dx, coarse_dy, ransac_thresh_px, detector_name)
            if res is not None:
                results.append(res)
    return results


def pool_correspondences(tile_results: List[TileCorrespondences], inliers_only: bool = True):
    xy_tif_all = []
    xy_las_all = []
    tile_id_all = []
    for i, t in enumerate(tile_results):
        if t.xy_tif.shape[0] == 0:
            continue
        mask = t.inlier_mask if inliers_only else np.ones(t.xy_tif.shape[0], dtype=bool)
        xy_tif_all.append(t.xy_tif[mask])
        xy_las_all.append(t.xy_las_raw[mask])
        tile_id_all.append(np.full(mask.sum(), i))
    if not xy_tif_all:
        return (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,), dtype=int))
    return (np.concatenate(xy_tif_all), np.concatenate(xy_las_all),
            np.concatenate(tile_id_all))
