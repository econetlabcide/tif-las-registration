"""
Stage 16 — Mandatory quality control.

Builds the registration report requested by the user and decides whether
the registration is considered reliable. If it is not, the main pipeline
(pipeline.py) must STOP before assigning NDVI, unless the user explicitly
forces it to continue (--force), in which case the user is warned
unambiguously that they are doing so under their own responsibility.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np


@dataclasses.dataclass
class QCThresholds:
    # CHANGE OF CRITERION (justified with data, see conversation): the threshold is
    # expressed in EQUIVALENT PIXELS of the fine registration grid actually
    # used (fine_gsd), not in absolute metres. An ORB-type corner detector
    # has a typical localisation noise of ~1-3 px, whatever the
    # resolution of the image it works on — expressing it in pixels is what
    # really generalises across different values of --fine-gsd. The previous
    # version fixed 0.06 m thinking of registering close to the native resolution
    # of the TIF (0.01756 m); at that scale 0.06 m is already ~3.4 px, so the new
    # criterion is consistent with the previous one in that case, but it stops
    # incorrectly penalising runs at a coarser fine_gsd.
    #
    # The default values (3.0 px RMSE, 6.0 px P95) were set with a reasonable
    # margin over a real run already independently validated by
    # ICP and by 4 different fitting models agreeing with each other: that
    # run gave RMSE=1.92 px, P95=3.28 px — the thresholds leave margin
    # (they are not fitted to the limit) but are not arbitrarily lax.
    max_rmse_val_px: float = 3.0
    max_p95_val_px: float = 6.0
    min_inliers: int = 40
    min_tiles_with_data: int = 4
    max_tile_std_m: float = 0.05
    subpixel_factor: float = 1.0       # rmse_val_px < subpixel_factor -> "subpixel"


@dataclasses.dataclass
class QCReport:
    crs_equivalent: bool
    coarse_dx_m: float
    coarse_dy_m: float
    model_name: str
    rotation_deg: float
    scale: float
    rmse_train_m: float
    rmse_val_m: float
    mae_val_m: float
    p95_val_m: float
    rmse_val_px: float
    p95_val_px: float
    n_inliers: int
    n_correspondences_total: int
    spatial_distribution_ok: bool
    is_subpixel: bool
    icp_extra_shift_m: Optional[float]
    icp_agrees: Optional[bool]
    reliable: bool
    reasons: list

    def print_report(self) -> None:
        print("=== TIF-LAS REGISTRATION ===")
        print(f"CRS equivalent:                   {'YES' if self.crs_equivalent else 'NO'}")
        print(f"Initial (coarse) shift:           X = {self.coarse_dx_m:+.3f} m")
        print(f"                                  Y = {self.coarse_dy_m:+.3f} m")
        print(f"Selected model:                   {self.model_name}")
        print(f"Rotation:                         {self.rotation_deg:+.4f} degrees")
        print(f"Scale:                            {self.scale:.6f}")
        print(f"Training RMSE:                    {self.rmse_train_m:.4f} m")
        print(f"Validation RMSE:                  {self.rmse_val_m:.4f} m")
        print(f"Validation MAE:                   {self.mae_val_m:.4f} m")
        print(f"Validation P95:                   {self.p95_val_m:.4f} m")
        print(f"Equivalent error in TIF pixels:   {self.rmse_val_px:.3f} px (P95: "
              f"{self.p95_val_px:.3f} px)")
        print(f"Inliers:                          {self.n_inliers} / {self.n_correspondences_total}")
        print(f"Spatial distribution:             {'OK' if self.spatial_distribution_ok else 'WARNING'}")
        print(f"Subpixel accuracy?:               {'YES' if self.is_subpixel else 'NO'}")
        if self.icp_extra_shift_m is not None:
            print(f"ICP cross-check (extra residual): {self.icp_extra_shift_m:.4f} m "
                  f"({'consistent' if self.icp_agrees else 'DIVERGES from the main model'})")
        print(f"Registration considered reliable?: {'YES' if self.reliable else 'NO'}")
        if self.reasons:
            print("Reasons:")
            for r in self.reasons:
                print(f"  - {r}")
        print()
        print("--- Note on what this accuracy means ---")
        print("These figures describe the RELATIVE accuracy of the registration between the TIF and the")
        print("LAS (how closely they coincide with each other once aligned), NOT the ABSOLUTE accuracy")
        print("of the georeferencing of either of them against real-world coordinates.")
        print("Without GNSS/RTK control points it is not possible to quantify the absolute")
        print("error: it is perfectly possible that both files share the same absolute")
        print("georeferencing bias and this report still shows a very low relative")
        print("RMSE. What this report guarantees is the internal TIF<->LAS consistency,")
        print("which is what is needed to assign NDVI correctly to each point — not a")
        print("validation of absolute position in the world.")
        print()


def build_and_evaluate(
    crs_equivalent: bool,
    coarse_dx_m: float, coarse_dy_m: float,
    fitted_model, val_metrics,
    n_correspondences_total: int,
    gsd_m: float,
    regional_consistency,
    icp_result=None,
    thresholds: QCThresholds = QCThresholds(),
    icp_crosscheck_mode: str = "required",
) -> QCReport:
    """`icp_crosscheck_mode`: 'required' (default) — if the ICP converges
    and disagrees, it counts as a reason for rejection, as always.
    'informational' — the ICP result is computed and printed all the
    same, but NEVER counts as a reason for rejection. Intended for
    --use-blob-correspondences: this project's ICP compares "path"
    skeletons, a completely different signal from the vegetation patches
    used by that mode — if the path mask is already known to be
    degenerate (e.g. the shape filter had to be reverted entirely for
    lack of structure), the ICP would be comparing the good blob result
    against noise, not a genuine independent check. With 'informational'
    the number is still visible, but the decision on how much it weighs
    is left to whoever runs it, not self-applied."""
    reasons = []

    if not crs_equivalent:
        reasons.append("CRS not equivalent: any low RMSE here could be misleading "
                        "if the underlying problem is a CRS one.")

    rmse_val_px = val_metrics.rmse_m / gsd_m
    p95_val_px = val_metrics.p95_m / gsd_m
    is_subpixel = rmse_val_px < thresholds.subpixel_factor

    max_rmse_val_m = thresholds.max_rmse_val_px * gsd_m
    max_p95_val_m = thresholds.max_p95_val_px * gsd_m

    spatial_ok = regional_consistency.coverage_ok and regional_consistency.consistency_ok
    if not regional_consistency.coverage_ok:
        reasons.append(f"Insufficient spatial coverage: only "
                        f"{regional_consistency.n_tiles_with_data} tiles with data "
                        f"(minimum {thresholds.min_tiles_with_data}).")
    if not regional_consistency.consistency_ok:
        reasons.append(f"Inconsistent shift between regions (std dx="
                        f"{regional_consistency.std_dx_m:.4f} m, dy="
                        f"{regional_consistency.std_dy_m:.4f} m): possible local deformation "
                        f"not captured by a single global model.")

    icp_extra_shift = None
    icp_agrees = None
    if icp_result is not None and icp_result.converged:
        icp_extra_shift = float(np.hypot(icp_result.extra_dx_m, icp_result.extra_dy_m))
        icp_agrees = icp_extra_shift <= max(max_rmse_val_m * 2, 2 * gsd_m)
        if not icp_agrees:
            if icp_crosscheck_mode == "required":
                reasons.append(f"The ICP cross-check on path skeletons finds an "
                                f"additional residual shift of {icp_extra_shift:.4f} m "
                                f"not explained by the main model.")
            else:
                print(f"  (ICP diverges: {icp_extra_shift:.4f} m — does NOT count as a reason for "
                      f"rejection because --icp-crosscheck-mode=informational. Check it "
                      f"yourself before blindly trusting the result.)")

    if fitted_model.n_train_inliers < thresholds.min_inliers:
        reasons.append(f"Too few inliers used in the final fit: "
                        f"{fitted_model.n_train_inliers} (minimum {thresholds.min_inliers}).")

    if val_metrics.rmse_m > max_rmse_val_m:
        reasons.append(f"Validation RMSE ({val_metrics.rmse_m:.4f} m = {rmse_val_px:.2f} px) "
                        f"above the threshold ({max_rmse_val_m:.4f} m = "
                        f"{thresholds.max_rmse_val_px:.1f} px).")

    if val_metrics.p95_m > max_p95_val_m:
        reasons.append(f"Validation P95 ({val_metrics.p95_m:.4f} m = {p95_val_px:.2f} px) "
                        f"above the threshold ({max_p95_val_m:.4f} m = "
                        f"{thresholds.max_p95_val_px:.1f} px).")

    icp_counts_for_reliability = (icp_agrees is not False) or icp_crosscheck_mode != "required"
    reliable = (
        crs_equivalent
        and spatial_ok
        and fitted_model.n_train_inliers >= thresholds.min_inliers
        and val_metrics.rmse_m <= max_rmse_val_m
        and val_metrics.p95_m <= max_p95_val_m
        and icp_counts_for_reliability
    )

    return QCReport(
        crs_equivalent=crs_equivalent,
        coarse_dx_m=coarse_dx_m, coarse_dy_m=coarse_dy_m,
        model_name=fitted_model.name, rotation_deg=fitted_model.rotation_deg,
        scale=fitted_model.scale,
        rmse_train_m=float("nan"),  # filled in elsewhere if computed on train
        rmse_val_m=val_metrics.rmse_m, mae_val_m=val_metrics.mae_m,
        p95_val_m=val_metrics.p95_m, rmse_val_px=rmse_val_px, p95_val_px=p95_val_px,
        n_inliers=fitted_model.n_train_inliers,
        n_correspondences_total=n_correspondences_total,
        spatial_distribution_ok=spatial_ok, is_subpixel=is_subpixel,
        icp_extra_shift_m=icp_extra_shift, icp_agrees=icp_agrees,
        reliable=reliable, reasons=reasons,
    )
