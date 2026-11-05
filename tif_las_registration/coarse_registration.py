"""
Stage C — Coarse registration.

Estimates an initial translation (dx, dy) that can be several metres,
using phase correlation (FFT) between the "distance fields" of the TIF and
of the LAS built in Stage B, both already resampled onto the SAME shared
grid (see grid_utils.py) at coarse resolution (e.g. 0.3-0.5 m/px) so that
the search is cheap and tolerates large shifts without having to limit
the search window to a few pixels.

Phase correlation finds the shift that maximises the correlation over the
WHOLE range representable by the grid (limited only by the `pad` margin
with which the grid was built, see grid_utils.make_grid), not a few
pixels around the origin.

This stage only estimates translation (not rotation/scale): its sole
purpose is to bring both sources close enough for Stage D (tile-based
feature matching) to have search windows that actually overlap. The final
rotation/scale estimate is made in Stage D with higher precision.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation


@dataclasses.dataclass
class CoarseResult:
    dx_m: float
    dy_m: float
    confidence: float  # normalised correlation peak, approximately 0-1
    method: str


def estimate_coarse_translation(tif_field: np.ndarray, las_field: np.ndarray,
                                 gsd: float) -> CoarseResult:
    """tif_field, las_field: float arrays of the same shape, on the same
    grid (see tif_representations/las_representations, field
    `distance_field`). Returns the shift (dx, dy) in METRES such that
    translating the LAS content by (dx, dy) aligns it with the TIF, in
    the world coordinate system (x=east, y=north).
    """
    a = np.nan_to_num(tif_field, nan=0.0)
    b = np.nan_to_num(las_field, nan=0.0)

    # Contrast normalisation: phase correlation is sensitive to the
    # relative scale of the two images; since both are distance fields
    # with similar semantics (positive inside the path, negative outside),
    # normalising by their standard deviation is enough.
    a = a / (a.std() + 1e-6)
    b = b / (b.std() + 1e-6)

    shift, error, diffphase = phase_cross_correlation(a, b, upsample_factor=20,
                                                        normalization=None)
    # shift comes as (row, col) = (delta_y_px, delta_x_px) such that
    # b shifted by -shift aligns with a. We convert to the world
    # convention: dy_m points north (row decreases northwards because
    # the grid origin is at the top-left corner).
    d_row, d_col = shift
    dx_m = float(d_col * gsd)
    dy_m = float(-d_row * gsd)

    confidence = float(np.clip(1.0 - error, 0.0, 1.0))

    return CoarseResult(dx_m=dx_m, dy_m=dy_m, confidence=confidence,
                         method="phase_cross_correlation")


def brute_force_cross_check(tif_field: np.ndarray, las_field: np.ndarray, gsd: float,
                             search_radius_m: float, step_m: float) -> CoarseResult:
    """Exhaustive translation search by normalised correlation, used as
    an independent cross-check of phase correlation (which, in scenes
    with repetitive texture, could in theory lock onto a secondary
    peak). It is slower, so it is used only as a one-off verification,
    not as the main method.

    FIXED: the previous version used np.roll() to simulate the shift,
    which is a CIRCULAR shift (content that "leaves" through one edge
    reappears on the opposite one). With large search radii (here up to
    ±20 m) that can produce spurious high scores that do not correspond
    to any real physical translation, especially near the edge of the
    search window — that is, exactly where the suspicious results we saw
    earlier fell. It is replaced by scipy.ndimage.shift with zero padding
    (cval=0), which is a real translation: content shifted outside the
    image is lost, it does not reappear on the opposite side.
    """
    a = np.nan_to_num(tif_field, nan=0.0)
    b = np.nan_to_num(las_field, nan=0.0)
    a = (a - a.mean()) / (a.std() + 1e-6)

    step_px = max(1, int(round(step_m / gsd)))
    radius_px = int(round(search_radius_m / gsd))

    best_score = -np.inf
    best_shift = (0, 0)
    for d_row in range(-radius_px, radius_px + 1, step_px):
        for d_col in range(-radius_px, radius_px + 1, step_px):
            b_shift = ndi.shift(b, shift=(d_row, d_col), order=0, mode="constant",
                                 cval=0.0, prefilter=False)
            # We only evaluate the region that STILL has real content from
            # both sources after the shift (this prevents the zero padding
            # itself from inflating the correlation at large shifts, since
            # two "empty" regions would correlate perfectly with each other
            # without saying anything about the real registration).
            valid_region = (b_shift != 0.0) | (b != 0.0)
            if valid_region.sum() < 0.05 * b.size:
                continue
            b_valid = b_shift[valid_region]
            if b_valid.std() < 1e-9:
                continue
            b_shift_n = (b_valid - b_valid.mean()) / (b_valid.std() + 1e-6)
            score = float(np.mean(a[valid_region] * b_shift_n))
            if score > best_score:
                best_score = score
                best_shift = (d_row, d_col)

    d_row, d_col = best_shift
    dx_m = float(d_col * gsd)
    dy_m = float(-d_row * gsd)
    confidence = float(np.clip(best_score, 0.0, 1.0))
    return CoarseResult(dx_m=dx_m, dy_m=dy_m, confidence=confidence,
                         method="brute_force_normalized_correlation")
