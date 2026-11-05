"""
Registration by SURVIVING-VEGETATION PATCHES (Option D of the discussion
with the user) — an approach completely different from everything above.

Instead of looking for paths (thin, elongated structures), this
technique looks for the opposite: COMPACT patches of high NDVI/greenness
inside a burnt area — islands of vegetation that survived the fire. Their
shape (centroid + size) is a geometric signal independent of whether the
path threshold works or not.

Instead of comparing texture (ORB on distance_field, as in
feature_matching.py), here the CENTROIDS of those patches are extracted
in each source separately (with no correspondence known beforehand) and
matched by a geometric RANSAC on the distances between pairs of points:
two patches in the TIF and two patches in the LAS are candidates for the
same pair of real objects if the distance between them is similar in
both sources (a translation+rotation does not change distances between
points, or changes them in a predictable way if there is also scale). It
is the same idea used by planetarium/astrophotography software to
automatically identify which stars in a photo correspond to which stars
in a catalogue, with no information other than their relative
arrangement.
"""
from __future__ import annotations

import dataclasses
import itertools

import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import label, regionprops

from .model_fitting import _kabsch_umeyama


def extract_vegetation_blobs_tif(ndvi: np.ndarray, valid: np.ndarray,
                                  min_area_px: float, max_area_px: float,
                                  min_solidity: float = 0.6, max_eccentricity: float = 0.9):
    """Patches of HIGH NDVI (surviving vegetation inside a burnt area) —
    the opposite of the path mask (low NDVI). 3-class Multi-Otsu, the
    high class is used. Returns (blobs, threshold, full binary mask — the
    latter useful to extract its outline and use it as an independent
    cross-check, see `boundary_points_from_mask`)."""
    from skimage.filters import threshold_multiotsu
    from skimage.morphology import opening, closing, disk

    vals = ndvi[valid]
    cortes = threshold_multiotsu(vals, classes=3)
    mask = valid & (ndvi >= cortes[1])
    mask = opening(mask, disk(1))
    mask = closing(mask, disk(2))
    blobs = extract_blobs(mask, min_area_px=min_area_px, max_area_px=max_area_px,
                           min_solidity=min_solidity, max_eccentricity=max_eccentricity)
    return blobs, float(cortes[1]), mask


def extract_vegetation_blobs_las(mean_rgb: np.ndarray, has_data: np.ndarray,
                                  min_area_px: float, max_area_px: float,
                                  min_solidity: float = 0.6, max_eccentricity: float = 0.9):
    """Patches of HIGH greenness in the LAS (surviving vegetation),
    equivalent to extract_vegetation_blobs_tif on the LAS side. Returns
    (blobs, threshold, full binary mask)."""
    from skimage.filters import threshold_otsu
    from skimage.morphology import opening, closing, disk

    r, g, b = mean_rgb[..., 0], mean_rgb[..., 1], mean_rgb[..., 2]
    total = r + g + b
    with np.errstate(invalid="ignore", divide="ignore"):
        greenness = np.where(total > 0, g / np.where(total == 0, np.nan, total), np.nan)
    valid_green = greenness[has_data & ~np.isnan(greenness)]
    if valid_green.size < 50:
        return [], None, np.zeros_like(has_data)
    thr = float(threshold_otsu(valid_green))
    mask = has_data & ~np.isnan(greenness) & (greenness >= thr)
    mask = opening(mask, disk(1))
    mask = closing(mask, disk(2))
    blobs = extract_blobs(mask, min_area_px=min_area_px, max_area_px=max_area_px,
                           min_solidity=min_solidity, max_eccentricity=max_eccentricity)
    return blobs, thr, mask


def boundary_points_from_mask(mask: np.ndarray, only_component_labels: set = None,
                               labeled: np.ndarray = None) -> np.ndarray:
    """Returns a boolean mask with only the OUTLINE (border) of `mask` --
    intended as input for ICP: instead of comparing only the centre of
    each patch (which is all that the geometric matching of
    match_blob_sets uses), it compares the complete SHAPE of the
    perimeter of all the vegetation patches at once. It is a second
    verification genuinely independent of the centroid correspondence,
    using the SAME signal (surviving vegetation), unlike the path-skeleton
    cross-check (which compares a completely different signal and, in
    post-burn, a degenerate one).

    If `only_component_labels` + `labeled` are passed (output of
    skimage.measure.label on the full mask), the outline is computed ONLY
    for those specific patches (e.g. those that turned out to be inliers
    in the matching) -- cleaner than all the candidate patches, many of
    which have no real counterpart.
    """
    from skimage.morphology import binary_erosion

    if only_component_labels is not None and labeled is not None:
        mask = np.isin(labeled, list(only_component_labels))

    eroded = binary_erosion(mask)
    boundary = mask & ~eroded
    return boundary


@dataclasses.dataclass
class Blob:
    row: float
    col: float
    area_px: float
    eccentricity: float
    solidity: float


def extract_blobs(mask: np.ndarray, min_area_px: int = 50, max_area_px: int = 20000,
                   min_solidity: float = 0.6, max_eccentricity: float = 0.9) -> list:
    """Extracts COMPACT patches (the opposite of 'roadlike'): high
    solidity, not too elongated, within a reasonable size range (so as to
    pick up neither single-pixel noise nor half the scene). Intended for
    surviving vegetation or any other recognisable compact patch."""
    labeled = label(mask)
    blobs = []
    for region in regionprops(labeled):
        if region.area < min_area_px or region.area > max_area_px:
            continue
        if region.solidity < min_solidity:
            continue
        if region.eccentricity > max_eccentricity:
            continue
        cy, cx = region.centroid
        blobs.append(Blob(row=cy, col=cx, area_px=float(region.area),
                           eccentricity=float(region.eccentricity),
                           solidity=float(region.solidity)))
    return blobs


@dataclasses.dataclass
class BlobMatchResult:
    n_blobs_a: int
    n_blobs_b: int
    n_inliers: int
    matrix_2x3: np.ndarray | None   # transform that takes points from B to A (world B -> world A)
    pts_a_matched: np.ndarray       # (M,2) in the same space as the `points_a` passed in
    pts_b_matched: np.ndarray       # (M,2) same for `points_b`


def _fast_2point_rigid(src2: np.ndarray, dst2: np.ndarray, allow_scale: bool) -> np.ndarray:
    """Rigid (or similarity) transformation that takes EXACTLY the 2
    points of src2 to the 2 points of dst2, by closed formula (no SVD).
    Used in the patch-matching loop, where hundreds of thousands of
    hypotheses are evaluated: with only 2 points, `_kabsch_umeyama` (which
    does an SVD decomposition per call) is unnecessarily expensive — this
    version is pure trigonometry, orders of magnitude faster per call."""
    vec_src = src2[1] - src2[0]
    vec_dst = dst2[1] - dst2[0]
    len_src = np.hypot(*vec_src)
    len_dst = np.hypot(*vec_dst)
    if len_src < 1e-9 or len_dst < 1e-9:
        raise ValueError("coincident points")

    angle = np.arctan2(vec_dst[1], vec_dst[0]) - np.arctan2(vec_src[1], vec_src[0])
    scale = (len_dst / len_src) if allow_scale else 1.0
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]]) * scale
    t = dst2[0] - R @ src2[0]
    M = np.zeros((2, 3))
    M[:2, :2] = R
    M[:, 2] = t
    return M


def match_blob_sets(points_a: np.ndarray, points_b: np.ndarray,
                     distance_tolerance: float, allow_scale: bool = False,
                     min_inliers: int = 3, inlier_threshold: float = None,
                     k_neighbors: int = 8) -> BlobMatchResult:
    """Matches two sets of points WITHOUT a correspondence known
    beforehand, using consistency of distances between pairs of
    NEIGHBOURING points ("star pattern matching" / astroalign style).
    `points_a`/`points_b`: (N,2) in WORLD coordinates (metres) of each
    source.

    `k_neighbors`: instead of trying ALL possible pairs of points (O(N²)
    pairs -- with hundreds of candidate patches per side it becomes
    intractable: 300x250 candidates, all-against-all, are ~1,400 million
    combinations), pairs are formed only between each point and its
    `k_neighbors` nearest neighbours WITHIN ITS OWN set. This is the same
    technique used in practice by constellation-identification programs:
    two patches that really correspond between TIF and LAS will
    typically be among the closest to each other within their own set. If
    the default value does not find enough inliers, raise this number
    (slower, but it considers more distant pairs).

    `distance_tolerance`: how much the distance between a pair of points
    of A and its corresponding candidate in B may differ, in metres, to
    propose them as a hypothesis (before verifying with the rest of the
    points). It must be generous if `allow_scale=True` (because the scale
    can also change the distance), stricter otherwise.

    `inlier_threshold`: radius (metres) to count a point as an inlier
    after applying the hypothetical transformation. By default,
    `distance_tolerance`.
    """
    if inlier_threshold is None:
        inlier_threshold = distance_tolerance

    n_a, n_b = len(points_a), len(points_b)
    if n_a < 2 or n_b < 2:
        return BlobMatchResult(n_a, n_b, 0, None, np.zeros((0, 2)), np.zeros((0, 2)))

    def _neighbor_pairs(points, k):
        n = len(points)
        kk = min(k + 1, n)  # +1: the point itself is always its own nearest neighbour (dist=0)
        tree = cKDTree(points)
        _, idx = tree.query(points, k=kk)
        if kk == 1:
            return []
        if kk == 2:
            idx = idx[:, None] if idx.ndim == 1 else idx
        pairs = set()
        for i in range(n):
            neighbors_i = idx[i] if kk > 1 else [idx[i]]
            for j in np.atleast_1d(neighbors_i):
                j = int(j)
                if j == i:
                    continue
                pairs.add((min(i, j), max(i, j)))
        return list(pairs)

    dist_a = np.linalg.norm(points_a[:, None, :] - points_a[None, :, :], axis=-1)
    dist_b = np.linalg.norm(points_b[:, None, :] - points_b[None, :, :], axis=-1)

    best_inliers = 0
    best_matrix = None
    best_pair = None

    pairs_a = _neighbor_pairs(points_a, k_neighbors)
    pairs_b = _neighbor_pairs(points_b, k_neighbors)

    # --- "Bucket" index by distance (avoids comparing EVERY pair of A against
    # EVERY pair of B, which is O(n_a^2 * n_b^2) and becomes intractable with more than
    # a hundred candidate patches per side -- with 300x250 candidates
    # it reaches ~1,400 million combinations). Instead, the pairs of B are
    # indexed by their distance (rounded to the tolerance size),
    # and for each pair of A only the B buckets compatible with
    # that distance are queried -- exactly the same result, far less work. ---
    bucket_w = max(distance_tolerance, 1e-6)
    buckets_b = {}
    for (k, l) in pairs_b:
        dkl = dist_b[k, l]
        if dkl < 1e-6:
            continue
        key = int(round(dkl / bucket_w))
        buckets_b.setdefault(key, []).append((k, l, dkl))

    def _candidates_for_distance(dab):
        if allow_scale:
            # with free scale, the distance in B can be between 0.5x and 2x
            # that of A (same range as was required before) -- all the
            # buckets within that distance range are queried.
            lo = int(np.floor((0.5 * dab) / bucket_w))
            hi = int(np.ceil((2.0 * dab) / bucket_w))
            out = []
            for key in range(lo, hi + 1):
                out.extend(buckets_b.get(key, []))
            return out
        else:
            key = int(round(dab / bucket_w))
            out = []
            for kk in (key - 1, key, key + 1):  # neighbouring buckets, because of rounding at the edge
                out.extend(buckets_b.get(kk, []))
            return out

    # --- Time estimate BEFORE starting the big loop, so as not to leave
    # whoever runs it without any clue of how long it will take. It counts
    # how many combinations it will really evaluate (cheap: a few ms) and
    # gives a warning with an estimate based on a measured cost of
    # ~0.09 ms per evaluated combination. ---
    total_candidates = 0
    for (i, j) in pairs_a:
        dab = dist_a[i, j]
        if dab < 1e-6:
            continue
        total_candidates += len(_candidates_for_distance(dab))
    total_iterations = total_candidates * 2  # the two correspondences (i,j)->(k,l) and (i,j)->(l,k)
    est_seconds = total_iterations * 0.00011
    print(f"  Patch matching: {len(pairs_a)} candidate pairs (TIF) x neighbours "
          f"of {len(pairs_b)} pairs (LAS) -> {total_iterations:,} geometric hypotheses to "
          f"evaluate. Estimated time: ~{est_seconds:.0f}s "
          f"({est_seconds/60:.1f} min). ", flush=True)
    if est_seconds > 600:
        print(f"  WARNING: the estimate exceeds 10 minutes. If you want to speed it up, lower "
              f"--blob-distance-tolerance-m (fewer candidates per bucket) or reduce the number of "
              f"candidate patches (higher --blob-min-area-m2, higher --blob-min-solidity).",
              flush=True)

    tree_a = cKDTree(points_a)  # built ONCE only, not on every hypothesis tried

    for (i, j) in pairs_a:
        dab = dist_a[i, j]
        if dab < 1e-6:
            continue
        for (k, l, dkl) in _candidates_for_distance(dab):
            if not allow_scale and abs(dkl - dab) > distance_tolerance:
                continue
            ratio = dkl / dab
            if allow_scale and not (0.5 < ratio < 2.0):
                continue

            # Try both possible correspondences (i->k,j->l) and (i->l,j->k)
            for (kk, ll) in [(k, l), (l, k)]:
                src2 = points_b[[kk, ll]]
                dst2 = points_a[[i, j]]
                try:
                    M = _fast_2point_rigid(src2, dst2, allow_scale=allow_scale)
                except ValueError:
                    continue
                pred_a = (M @ np.concatenate(
                    [points_b, np.ones((n_b, 1))], axis=1).T).T
                dists, idx = tree_a.query(pred_a, k=1)
                inliers = dists <= inlier_threshold
                n_in = int(inliers.sum())
                if n_in > best_inliers:
                    best_inliers = n_in
                    best_matrix = M
                    best_pair = (idx, inliers)

    if best_matrix is None or best_inliers < min_inliers:
        return BlobMatchResult(n_a, n_b, best_inliers if best_matrix is not None else 0,
                                None, np.zeros((0, 2)), np.zeros((0, 2)))

    idx, inliers = best_pair
    pts_b_matched = points_b[inliers]
    pts_a_matched = points_a[idx[inliers]]

    # Final refit with ALL the inliers found (not just the seed pair)
    M_final = _kabsch_umeyama(pts_b_matched, pts_a_matched, allow_scale=allow_scale)

    return BlobMatchResult(n_a, n_b, best_inliers, M_final, pts_a_matched, pts_b_matched)
