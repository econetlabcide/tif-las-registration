"""
Stage A — Geospatial validation.

Checks, BEFORE attempting any registration, that the TIF and LAS are
comparable: same CRS (verified with pyproj, not by string comparison),
same units, real overlap of bounds, and that the LAS coordinates that
will be used are the real ones (applying the header's scale+offset), not
the raw integers.

None of this corrects misalignment — it only rules out that the problem
is actually a basic georeferencing incompatibility (different CRS,
different units, files that do not overlap) before spending time on a
fine registration that would make no sense.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import laspy
import numpy as np
import pyproj
import rasterio


@dataclasses.dataclass
class CRSValidationResult:
    tif_crs_str: str
    las_crs_str: str
    crs_equivalent_strict: bool     # pure result of pyproj.CRS.equals() / authority
    crs_equivalent: bool            # the one used by the rest of the pipeline: strict, OR negligible numerical difference
    crs_check_method: str
    practical_offset_m: Optional[float]  # real shift computed between both CRS, if it could be computed
    tif_units: str
    las_units: Optional[str]
    units_match: bool
    tif_bounds: tuple
    las_bounds: tuple
    overlap_bounds: Optional[tuple]
    overlap_pct_of_las: float
    warnings: list

    def is_ok(self) -> bool:
        return self.crs_equivalent and self.units_match and self.overlap_pct_of_las > 0

    def print_report(self) -> None:
        print("=== STAGE A: GEOSPATIAL VALIDATION ===")
        print(f"TIF CRS: {self.tif_crs_str}")
        print(f"LAS CRS: {self.las_crs_str}")
        print(f"Equivalent CRS in the strict sense? (method: {self.crs_check_method}): "
              f"{'YES' if self.crs_equivalent_strict else 'NO'}")
        if self.practical_offset_m is not None:
            print(f"REAL numerical shift between both CRS in the plot area: "
                  f"{self.practical_offset_m:.4f} m (computed by transforming a "
                  f"representative point with pyproj, not an assumption)")
        print(f"Considered equivalent for the practical purposes of the registration?: "
              f"{'YES' if self.crs_equivalent else 'NO'}")
        print(f"TIF units: {self.tif_units} | LAS units: {self.las_units} "
              f"| do they match? {'YES' if self.units_match else 'NO'}")
        print(f"TIF bounds: {self.tif_bounds}")
        print(f"LAS bounds: {self.las_bounds}")
        if self.overlap_bounds is not None:
            print(f"Overlap: {self.overlap_bounds} "
                  f"({self.overlap_pct_of_las:.1f}% of the LAS extent)")
        else:
            print("Overlap: NONE")
        for w in self.warnings:
            print(f"  WARNING: {w}")
        print()


def _crs_equivalent(tif_crs: rasterio.crs.CRS, las_crs) -> tuple:
    """Compares two CRS with pyproj instead of by string.

    The same EPSG:32630 can be represented as a short code or as a full
    WKT with different parameter names: the string comparison (the one
    done by the original script) gives a false "different" in that case.
    pyproj.CRS.equals() normalises both representations before comparing,
    and as a fallback we directly compare the authority code (EPSG) of
    each one if equals() is not conclusive (e.g. WKT1 vs WKT2 with
    slightly different precision metadata).
    """
    try:
        c1 = pyproj.CRS.from_user_input(str(tif_crs))
        c2 = pyproj.CRS.from_user_input(str(las_crs))
    except Exception as e:
        return False, f"error parsing CRS with pyproj: {e}"

    if c1.equals(c2):
        return True, "pyproj CRS.equals() (full semantic comparison)"

    auth1 = c1.to_authority()
    auth2 = c2.to_authority()
    if auth1 is not None and auth2 is not None and auth1 == auth2:
        return True, f"same authority code {auth1} (strict equals() was negative, " \
                      f"probably due to WKT format differences/non-geometric metadata)"

    return False, "pyproj CRS.equals() negative and authority codes different or absent"


def _practical_offset_m(tif_crs, las_crs, representative_point: tuple) -> Optional[float]:
    """Computes the REAL numerical difference (in metres) between
    transforming a representative point from one CRS to the other, using
    the official transformation that pyproj finds between them — instead
    of assuming a priori that "different CRS" implies a large shift.

    Why this function exists: it was checked with a real case (WGS84
    EPSG:32630 vs ETRS89 EPSG:3042, the post-burn TIF/LAS combination of
    this project) that, although pyproj.CRS.equals() declares them NOT
    equivalent (they are different CRS definitions, with different
    datums), the ONLY official transformation recognised between the two
    in Europe (EPSG:1149, "ETRS89 to WGS 84 (1)") is a null shift by
    convention — the real numerical difference computed for this project's
    plot was ~0.0001 m, insignificant compared with the registration
    thresholds (several cm at the very least). Penalising the reliability
    of the registration for this would be a false alarm. This function
    generalises that check: the real shift is computed for the specific
    case instead of assuming a fixed value, so IF in the future a CRS
    combination with a large real difference appears (e.g. ED50 vs WGS84,
    which in Spain do differ by tens to hundreds of metres), it will
    still be detected correctly.

    Returns None if the transformation cannot be computed (e.g. there is
    no known transformation path between those two CRS).
    """
    try:
        transformer = pyproj.Transformer.from_crs(las_crs, tif_crs, always_xy=True)
        x0, y0 = representative_point
        x1, y1 = transformer.transform(x0, y0)
        return float(np.hypot(x1 - x0, y1 - y0))
    except Exception:
        return None


def validate(tif_path: str, las_path: str, assume_las_crs: str = None,
             practical_equivalence_tolerance_m: float = 0.1) -> CRSValidationResult:
    """`assume_las_crs`: if given (e.g. "EPSG:32630"), it is used as the
    LAS CRS when the file itself declares none in its VLRs — common after
    exporting/cropping/"point pick" in some tools (e.g. CloudCompare),
    which may not preserve the CRS VLR even though the numerical
    coordinates remain the same. It is the user's responsibility to
    confirm that this assumption is correct: here the user is only
    explicitly warned that it is being made, it is never assumed
    silently.

    `practical_equivalence_tolerance_m`: if the CRS are not strictly
    equivalent according to pyproj but the REAL numerical difference
    computed (see `_practical_offset_m`) is smaller than this threshold,
    they are considered equivalent FOR THE PRACTICAL PURPOSES of the
    registration (not penalised in the quality report). 0.1 m by default:
    far below any accuracy threshold used by this pipeline, so a CRS
    difference below this is indistinguishable from the normal noise of
    the registration — but it still detects genuinely large datum
    differences (e.g. ED50, which differs by tens/hundreds of metres from
    WGS84 in Spain).
    """
    warnings = []

    with rasterio.open(tif_path) as src:
        tif_crs = src.crs
        tif_bounds = tuple(src.bounds)
        tif_units = tif_crs.linear_units if tif_crs is not None else "unknown"

    with laspy.open(las_path) as f:
        header = f.header
        las_crs = header.parse_crs()
        # REAL coordinates: the header's mins/maxs ALREADY have scale+offset
        # applied (unlike the raw X,Y,Z of each point, which are
        # unscaled integers). See note in apply_fusion.py.
        las_bounds = (header.mins[0], header.mins[1], header.maxs[0], header.maxs[1])
        try:
            las_units = las_crs.axis_info[0].unit_name if las_crs is not None else None
        except Exception:
            las_units = None

    if las_crs is None:
        if assume_las_crs is not None:
            warnings.append(f"The LAS does not declare a CRS in its VLRs. It is ASSUMED, because you "
                             f"explicitly indicated it with --assume-las-crs, that its CRS is "
                             f"{assume_las_crs}. This has NOT been verified by the program: "
                             f"if that assumption is incorrect, the whole subsequent registration will be "
                             f"invalid even if the metrics look good.")
            las_crs = pyproj.CRS.from_user_input(assume_las_crs)
            crs_equivalent_strict, method = _crs_equivalent(tif_crs, las_crs)
        else:
            warnings.append("The LAS does not declare a CRS in its VLRs. Equivalence cannot be validated; "
                             "the CRS will be assumed to be the same as that of the TIF, under your responsibility. "
                             "You can make that assumption explicit (recommended) with --assume-las-crs.")
            crs_equivalent_strict, method = False, "LAS without declared CRS"
    else:
        crs_equivalent_strict, method = _crs_equivalent(tif_crs, las_crs)

    practical_offset_m = None
    crs_equivalent = crs_equivalent_strict
    if not crs_equivalent_strict and las_crs is not None:
        # The REAL shift between both CRS is computed for the plot area
        # (centre of the LAS bounds), instead of assuming that "not
        # strictly equivalent" implies a large error.
        cx = (las_bounds[0] + las_bounds[2]) / 2
        cy = (las_bounds[1] + las_bounds[3]) / 2
        practical_offset_m = _practical_offset_m(tif_crs, las_crs, (cx, cy))
        if practical_offset_m is not None and practical_offset_m <= practical_equivalence_tolerance_m:
            crs_equivalent = True
            warnings.append(
                f"CRS formally different according to pyproj, BUT the real numerical shift "
                f"computed between them for this plot is only {practical_offset_m:.4f} m "
                f"(< {practical_equivalence_tolerance_m} m) — they are considered equivalent for the "
                f"practical purposes of the registration and are NOT penalised in the quality report. "
                f"Verified with pyproj.Transformer, not assumed.")

    units_match = True
    if las_units is not None and tif_units is not None:
        units_match = las_units.lower().startswith(str(tif_units).lower()[:3])
        if not units_match:
            warnings.append(f"TIF units ({tif_units}) and LAS units ({las_units}) do not seem "
                             f"to match. Check manually.")

    ox0 = max(tif_bounds[0], las_bounds[0])
    oy0 = max(tif_bounds[1], las_bounds[1])
    ox1 = min(tif_bounds[2], las_bounds[2])
    oy1 = min(tif_bounds[3], las_bounds[3])
    if ox0 < ox1 and oy0 < oy1:
        overlap_bounds = (ox0, oy0, ox1, oy1)
        area_overlap = (ox1 - ox0) * (oy1 - oy0)
        area_las = (las_bounds[2] - las_bounds[0]) * (las_bounds[3] - las_bounds[1])
        overlap_pct = 100 * area_overlap / area_las if area_las > 0 else 0.0
    else:
        overlap_bounds = None
        overlap_pct = 0.0
        warnings.append("The TIF and LAS do not overlap at all: check CRS/offsets before "
                         "continuing. Registration makes no sense without overlap.")

    if not crs_equivalent:
        warnings.append("Declared CRS NOT equivalent according to pyproj, AND the real numerical "
                         "difference (if it could be computed) exceeds the tolerance margin. This alone "
                         "can explain a large systematic shift. Investigate before "
                         "trusting any subsequent geometric registration.")

    result = CRSValidationResult(
        tif_crs_str=str(tif_crs),
        las_crs_str=str(las_crs),
        crs_equivalent_strict=crs_equivalent_strict,
        crs_equivalent=crs_equivalent,
        crs_check_method=method,
        practical_offset_m=practical_offset_m,
        tif_units=str(tif_units),
        las_units=str(las_units),
        units_match=units_match,
        tif_bounds=tif_bounds,
        las_bounds=las_bounds,
        overlap_bounds=overlap_bounds,
        overlap_pct_of_las=overlap_pct,
        warnings=warnings,
    )
    return result
