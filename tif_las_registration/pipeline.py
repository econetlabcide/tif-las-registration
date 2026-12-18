"""
Main orchestrator of the TIF<->LAS registration + NDVI fusion pipeline.

Runs, for ONE epoch (pre-burn or post-burn, each separately
—never mixing both—):

    TIF + LAS
        -> Stage A: CRS/metadata validation
        -> Stage B: 2D structural representations (TIF and LAS)
        -> Stage C: coarse registration (translation, tolerates several metres)
        -> Stage D/E: fine registration by tiles + spatial consistency
        -> Model fitting and selection (translation/rigid/similarity/affine)
        -> Independent validation (train/val split)
        -> ICP cross-check on path skeletons
        -> Stage 16: quality-control report + reliable/not reliable decision
        -> Stage 17: control visualisations
        -> Stages 18-21: apply transformation + sample NDVI + write LAS

Usage:
    python -m tif_las_registration.pipeline \
        --tif preburn_ndvi.tif --las preburn.las --out preburn_fusion.las \
        --viz-dir viz_preburn/

    python -m tif_las_registration.pipeline \
        --tif postburn_ndvi.tif --las postburn.las --out postburn_fusion.las \
        --viz-dir viz_postburn/
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from . import crs_validation
from . import grid_utils
from . import tif_representations
from . import las_representations
from . import coarse_registration
from . import feature_matching
from . import blob_matching
from . import regional_consistency
from . import model_fitting
from . import icp2d
from . import cpd_registration
from . import qc_report as qc_report_mod
from . import visualization
from . import apply_fusion
from . import band_fusion


def run_pipeline(
    tif_path: str,
    las_path: str,
    out_path: str,
    viz_dir: str | None = None,
    coarse_gsd: float = 0.4,
    coarse_search_margin_m: float = 20.0,
    coarse_min_confidence_to_trust: float = 0.5,
    fine_gsd: float = 0.08,
    n_tiles_x: int = 4,
    n_tiles_y: int = 4,
    spatial_consistency_cell_m: float = 15.0,
    qc_consistency_basis: str = "residual",
    icp_default_max_corr_dist_m: float = 1.0,
    icp_min_corr_for_trust: int = 300,
    try_cpd: bool = False,
    apply_cpd: bool = False,
    cpd_alpha: float = 2.0,
    cpd_beta: float = 2.0,
    cpd_max_control_points: int = 3000,
    assume_las_crs: str | None = None,
    allow_crs_mismatch: bool = False,
    tif_threshold_mode: str = "otsu",
    tif_percentile: float = 15.0,
    las_threshold_mode: str = "otsu",
    las_percentile: float = 15.0,
    las_signal: str = "greenness",
    tif_max_half_width_m: float | None = None,
    las_max_half_width_m: float | None = None,
    tif_shape_filter_mode: str = "loose",
    las_shape_filter_mode: str = "loose",
    shape_min_length_m: float = 10.0,
    shape_solidity_max: float = 0.5,
    shape_extent_max: float = 0.15,
    use_blob_correspondences: bool = False,
    blob_min_area_m2: float = 1.0,
    blob_max_area_m2: float = 400.0,
    blob_min_solidity: float = 0.6,
    blob_max_eccentricity: float = 0.9,
    blob_distance_tolerance_m: float = 3.0,
    blob_k_neighbors: int = 8,
    icp_crosscheck_mode: str = "required",
    export_all_models: bool = False,
    ransac_thresh_px_fine: float = 4.0,
    detector_name: str = "akaze",
    val_fraction: float = 0.3,
    outlier_mad_thresh: float = 5.0,
    outlier_min_abs_m: float = 1.0,
    outlier_max_abs_m: float | None = None,
    campo: str = "raster_value",
    banda: int = 1,
    valor_invalido: float = -9999.0,
    interpolation: str = "bilinear",
    force: bool = False,
    skip_correction: bool = False,
    bake_transform_into_xy: bool = True,
    qc_thresholds: qc_report_mod.QCThresholds | None = None,
    seed: int = 0,
    multispectral_bands: dict | None = None,
) -> dict:
    qc_thresholds = qc_thresholds or qc_report_mod.QCThresholds()
    if viz_dir:
        os.makedirs(viz_dir, exist_ok=True)

    # ---------------- Stage A ----------------
    crs_result = crs_validation.validate(tif_path, las_path, assume_las_crs=assume_las_crs)
    crs_result.print_report()
    if crs_result.overlap_bounds is None:
        raise RuntimeError("The TIF and LAS do not overlap: aborting before wasting time on "
                            "a registration that makes no geometric sense.")
    if not crs_result.crs_equivalent and not force and not allow_crs_mismatch:
        raise RuntimeError(
            "The LAS declares a CRS that pyproj does NOT consider equivalent to that of the TIF "
            "(see above for which is which). This may be because: (a) the LAS does not declare a "
            "CRS and --assume-las-crs has not been given, in which case confirm it that way if "
            "you know it is the same system; or (b) the CRS are GENUINELY different (e.g. "
            "different datums, such as ETRS89 vs WGS84 — common in Spain, with a typical "
            "difference of ~0.5-1 m that grows over time). If it is case (b) and the expected "
            "difference is small compared with the size of the plot (so that approximating it "
            "as a constant 2D translation is reasonable — the feature-based registration itself "
            "will absorb it anyway), run again adding --allow-crs-mismatch to continue while "
            "explicitly acknowledging the difference, without silently discarding it "
            "and without disabling the rest of the quality controls (unlike --force, which "
            "also skips the final validation).")
    if not crs_result.crs_equivalent and allow_crs_mismatch:
        print("  WARNING: continuing even though the CRS are NOT equivalent, because "
              "--allow-crs-mismatch was passed explicitly. The feature-based registration will "
              "empirically correct any resulting constant shift (e.g. datum difference), "
              "but this does NOT replace a correct geodetic reprojection if the "
              "real difference turns out to be larger than expected for this plot scale.")
        print()

    las_bounds = crs_result.las_bounds

    # ---------------- Stage B (coarse) + Stage C ----------------
    print("=== STAGE B (coarse resolution) + STAGE C: COARSE REGISTRATION ===")
    coarse_grid = grid_utils.make_grid(las_bounds, gsd=coarse_gsd, pad=coarse_search_margin_m)
    tif_coarse = tif_representations.build_tif_structural_representation(
        tif_path, coarse_grid, threshold_mode=tif_threshold_mode, percentile=tif_percentile,
        max_half_width_m=tif_max_half_width_m, shape_filter_mode=tif_shape_filter_mode,
        shape_min_length_m=shape_min_length_m, shape_solidity_max=shape_solidity_max,
        shape_extent_max=shape_extent_max)
    las_coarse = las_representations.build_las_structural_representation(
        las_path, coarse_grid, threshold_mode=las_threshold_mode, percentile=las_percentile,
        signal=las_signal, max_half_width_m=las_max_half_width_m,
        shape_filter_mode=las_shape_filter_mode, shape_min_length_m=shape_min_length_m,
        shape_solidity_max=shape_solidity_max, shape_extent_max=shape_extent_max)

    print(f"  % ground/path in TIF (coarse grid): {tif_coarse.pct_ground:.2f}% "
          f"(NDVI threshold [{tif_threshold_mode}]: {tif_coarse.threshold_used:.4f})")
    if las_coarse.used_color_fallback_to_density:
        print("  WARNING: this LAS has no usable RGB; it has fallen back to point "
              "density, which in earlier tests with real data turned out to be dominated by "
              "flight-overlap bands. Treat the result with caution.")
    else:
        print(f"  LAS signal: RGB greenness (G/(R+G+B)). Threshold [{las_threshold_mode}]: "
              f"{las_coarse.greenness_threshold_used:.4f}")

    candidate_coarse_results = {}
    for polarity, variant in las_coarse.variants.items():
        print(f"  % ground/path in LAS ({polarity}, coarse): {variant.pct_ground:.2f}%")
        res = coarse_registration.estimate_coarse_translation(
            tif_coarse.distance_field, variant.distance_field, gsd=coarse_gsd)
        candidate_coarse_results[polarity] = res
        print(f"    -> dx={res.dx_m:+.3f} m, dy={res.dy_m:+.3f} m, "
              f"confidence={res.confidence:.3f} (phase)")

    chosen_polarity = max(candidate_coarse_results, key=lambda k: candidate_coarse_results[k].confidence)
    coarse_result = candidate_coarse_results[chosen_polarity]
    print(f"  Chosen hypothesis: '{chosen_polarity}' "
          f"(highest phase-correlation confidence against the TIF)")

    if coarse_result.confidence < 0.3:
        print("  WARNING: low confidence even in the better of the two hypotheses; the choice "
              "by phase correlation is not very reliable at this level (the confidences of both "
              "hypotheses may be almost equal, i.e. noise). Running a reinforcing exhaustive "
              "search over BOTH hypotheses and keeping the one with the highest score...")
        # Both hypotheses are compared with the SAME metric (the score of the exhaustive search).
        # Previously the exhaustive score of each hypothesis was compared against the PHASE confidence
        # of the hypothesis chosen first, i.e. two different quantities; a near-tie between them (e.g.
        # 0.229 phase vs 0.227 exhaustive) could keep a hypothesis whose exhaustive score was 0.000.
        best_polarity, best_result = None, None
        for polarity, variant in las_coarse.variants.items():
            bf = coarse_registration.brute_force_cross_check(
                tif_coarse.distance_field, variant.distance_field,
                gsd=coarse_gsd, search_radius_m=coarse_search_margin_m, step_m=coarse_gsd)
            print(f"  Exhaustive search ('{polarity}'): dx={bf.dx_m:+.3f} m, "
                  f"dy={bf.dy_m:+.3f} m (score={bf.confidence:.3f})")
            if best_result is None or bf.confidence > best_result.confidence:
                best_polarity, best_result = polarity, bf
        if best_polarity != chosen_polarity:
            print(f"  Hypothesis changed from '{chosen_polarity}' to '{best_polarity}' "
                  f"after the exhaustive search.")
        chosen_polarity, coarse_result = best_polarity, best_result
    print(f"  Final coarse shift: dx={coarse_result.dx_m:+.3f} m, "
          f"dy={coarse_result.dy_m:+.3f} m (confidence={coarse_result.confidence:.3f}, "
          f"method={coarse_result.method})")

    if coarse_result.confidence < coarse_min_confidence_to_trust:
        print(f"  WARNING: the final confidence ({coarse_result.confidence:.3f}) is still below "
              f"the minimum threshold for trusting a shift ({coarse_min_confidence_to_trust}). "
              f"Applying this shift would carry a doubtful bias into ALL the following "
              f"stages (Stage D/E would compare tiles at the wrong position, and "
              f"any match that ORB finds there would be, at most, self-consistent "
              f"but not necessarily correct). Instead, this shift is discarded "
              f"and Stage D/E starts from the ORIGINAL position of the LAS (dx=0, dy=0) — if "
              f"the real misalignment is small (or non-existent), this gives ORB the "
              f"chance to find the true structure without the bias of a bad starting "
              f"point.")
        coarse_result = coarse_registration.CoarseResult(
            dx_m=0.0, dy_m=0.0, confidence=coarse_result.confidence,
            method="descartado_por_baja_confianza_usando_identidad")
    print()

    if viz_dir:
        visualization.plot_structural_diagnostic(
            tif_coarse.ndvi, "ndvi", tif_coarse.valid, tif_coarse.ground_mask,
            tif_coarse.ground_mask_roadlike, tif_coarse.skeleton,
            "TIF — Stage B (coarse)", os.path.join(viz_dir, "00a_mascara_tif_gruesa.png"))
        chosen_variant_coarse = las_coarse.variants[chosen_polarity]
        visualization.plot_structural_diagnostic(
            las_coarse.mean_rgb, "rgb" if las_coarse.mean_rgb is not None else "none",
            las_coarse.has_data, chosen_variant_coarse.ground_mask,
            chosen_variant_coarse.ground_mask_roadlike, chosen_variant_coarse.skeleton,
            f"LAS ('{chosen_polarity}') — Stage B (coarse)",
            os.path.join(viz_dir, "00b_mascara_las_gruesa.png"))

    # ---------------- Stage B (fine) ----------------
    print("=== STAGE B (fine resolution) ===")
    fine_pad = max(2.0, 3 * fine_gsd * 50)  # margin for tile overlap
    fine_grid = grid_utils.make_grid(las_bounds, gsd=fine_gsd, pad=fine_pad)
    tif_fine = tif_representations.build_tif_structural_representation(
        tif_path, fine_grid, threshold_mode=tif_threshold_mode, percentile=tif_percentile,
        max_half_width_m=tif_max_half_width_m, shape_filter_mode=tif_shape_filter_mode,
        shape_min_length_m=shape_min_length_m, shape_solidity_max=shape_solidity_max,
        shape_extent_max=shape_extent_max)
    las_fine_full = las_representations.build_las_structural_representation(
        las_path, fine_grid, shift_x=coarse_result.dx_m, shift_y=coarse_result.dy_m,
        threshold_mode=las_threshold_mode, percentile=las_percentile,
        signal=las_signal, max_half_width_m=las_max_half_width_m,
        shape_filter_mode=las_shape_filter_mode, shape_min_length_m=shape_min_length_m,
        shape_solidity_max=shape_solidity_max, shape_extent_max=shape_extent_max)
    las_fine = las_fine_full.variants[chosen_polarity]
    print(f"  Fine grid: {fine_grid.width}x{fine_grid.height} px @ {fine_gsd} m/px")
    print(f"  % ground/path in TIF (fine): {tif_fine.pct_ground:.2f}%")
    print(f"  % ground/path in LAS (fine, '{chosen_polarity}', pre-corrected): "
          f"{las_fine.pct_ground:.2f}%")
    print()

    if viz_dir:
        visualization.plot_structural_diagnostic(
            tif_fine.ndvi, "ndvi", tif_fine.valid, tif_fine.ground_mask,
            tif_fine.ground_mask_roadlike, tif_fine.skeleton,
            "TIF — Stage B (fine)", os.path.join(viz_dir, "00c_mascara_tif_fina.png"))
        visualization.plot_structural_diagnostic(
            las_fine_full.mean_rgb, "rgb" if las_fine_full.mean_rgb is not None else "none",
            las_fine_full.has_data, las_fine.ground_mask,
            las_fine.ground_mask_roadlike, las_fine.skeleton,
            f"LAS ('{chosen_polarity}') — Stage B (fine, already pre-shifted)",
            os.path.join(viz_dir, "00d_mascara_las_fina.png"))

    # ---------------- Stage D/E ----------------
    veg_mask_tif, veg_mask_las = None, None  # only filled in blob mode; used
                                              # further down for its own ICP cross-check
    if use_blob_correspondences:
        print("=== STAGE D/E: MATCHING BY SURVIVING-VEGETATION PATCHES ===")
        print("  (--use-blob-correspondences: instead of ORB by tiles, compact patches of "
              "high NDVI/greenness -- vegetation that survived the fire -- are sought and "
              "matched by geometric pattern, without depending on path texture.)")
        min_area_px = blob_min_area_m2 / (fine_gsd ** 2)
        max_area_px = blob_max_area_m2 / (fine_gsd ** 2)

        blobs_tif, thr_tif_veg, veg_mask_tif = blob_matching.extract_vegetation_blobs_tif(
            tif_fine.ndvi, tif_fine.valid, min_area_px, max_area_px,
            blob_min_solidity, blob_max_eccentricity)
        blobs_las, thr_las_veg, veg_mask_las = blob_matching.extract_vegetation_blobs_las(
            las_fine_full.mean_rgb, las_fine_full.has_data, min_area_px, max_area_px,
            blob_min_solidity, blob_max_eccentricity)
        print(f"  Candidate patches TIF: {len(blobs_tif)} (NDVI threshold={thr_tif_veg:.4f}) | "
              f"LAS: {len(blobs_las)} "
              f"(greenness threshold={thr_las_veg:.4f})" if thr_las_veg is not None else "")

        if len(blobs_tif) < 2 or len(blobs_las) < 2:
            raise RuntimeError(
                f"Too few candidate vegetation patches (TIF={len(blobs_tif)}, "
                f"LAS={len(blobs_las)}) to attempt a geometric-pattern "
                f"matching. Try relaxing --blob-min-area-m2/--blob-min-solidity.")

        pts_tif_px = np.array([[bl.row, bl.col] for bl in blobs_tif])
        pts_las_px = np.array([[bl.row, bl.col] for bl in blobs_las])
        x_tif, y_tif = fine_grid.pixel_to_world(pts_tif_px[:, 1], pts_tif_px[:, 0])
        # The LAS centroids are extracted on the grid ALREADY pre-shifted by Stage
        # C (like las_fine): that shift must be undone so that
        # xy_las_all is in RAW LAS coordinates, as everything that follows expects.
        x_las_shifted, y_las_shifted = fine_grid.pixel_to_world(pts_las_px[:, 1], pts_las_px[:, 0])
        x_las = x_las_shifted - coarse_result.dx_m
        y_las = y_las_shifted - coarse_result.dy_m
        xy_tif_blobs = np.stack([x_tif, y_tif], axis=1)
        xy_las_blobs = np.stack([x_las, y_las], axis=1)

        blob_result = blob_matching.match_blob_sets(
            xy_tif_blobs, xy_las_blobs, distance_tolerance=blob_distance_tolerance_m,
            allow_scale=False, min_inliers=3, k_neighbors=blob_k_neighbors)
        print(f"  Inliers found: {blob_result.n_inliers} out of {len(blobs_tif)} (TIF) / "
              f"{len(blobs_las)} (LAS) candidates")
        print()

        if blob_result.n_inliers < 8:
            raise RuntimeError(
                f"Only {blob_result.n_inliers} inlier correspondences of "
                f"vegetation patches were obtained: insufficient to fit and validate a model "
                f"with confidence.")

        xy_tif_all = blob_result.pts_a_matched
        xy_las_all = blob_result.pts_b_matched
        # Pseudo-tile-ids for the stratified train/val split: the same
        # n_tiles_x × n_tiles_y grid that ORB would use is reused, only to GROUP (not to
        # match anything again within each one).
        cols_t, rows_t = fine_grid.world_to_pixel(xy_tif_all[:, 0], xy_tif_all[:, 1])
        tile_w = fine_grid.width / n_tiles_x
        tile_h = fine_grid.height / n_tiles_y
        tile_ids = (np.clip((cols_t // tile_w).astype(int), 0, n_tiles_x - 1)
                    + n_tiles_x * np.clip((rows_t // tile_h).astype(int), 0, n_tiles_y - 1))
        regional_result = None  # the crop-tile analysis does not apply here; only the real spatial one, further down
        ransac_thresh_m = blob_distance_tolerance_m
    else:
        print("=== STAGE D/E: MATCHING BY TILES ===")
        ransac_thresh_m = ransac_thresh_px_fine * fine_gsd
        effective_detector = ("akaze" if detector_name == "akaze" and feature_matching._HAS_AKAZE
                              else "orb")
        print(f"  Feature detector: requested '{detector_name}', effective "
              f"'{effective_detector}' (depends on the OpenCV build: "
              f"{getattr(feature_matching.cv2, '__version__', 'unknown')}; "
              f"with OpenCV 5.x there is no AKAZE and ORB is used).")
        tile_results = feature_matching.match_all_tiles(
            tif_fine.distance_field, las_fine.distance_field, fine_grid,
            coarse_result.dx_m, coarse_result.dy_m,
            n_tiles_x=n_tiles_x, n_tiles_y=n_tiles_y, ransac_thresh_px=ransac_thresh_px_fine,
            detector_name=detector_name)

        n_kp_tif_total = sum(t.n_keypoints_tif for t in tile_results)
        n_kp_las_total = sum(t.n_keypoints_las for t in tile_results)
        n_matches_total = sum(t.n_matches_raw for t in tile_results)
        n_inliers_total = sum(t.n_inliers for t in tile_results)
        print(f"  Keypoints TIF: {n_kp_tif_total} | Keypoints LAS: {n_kp_las_total}")
        print(f"  Initial correspondences (Lowe ratio): {n_matches_total}")
        print(f"  Inliers after per-tile RANSAC: {n_inliers_total} "
              f"({100*n_inliers_total/max(1,n_matches_total):.1f}%)")

        regional_result = regional_consistency.analyze(
            tile_results, consistency_max_std_m=qc_thresholds.max_tile_std_m,
            coverage_min_tiles=qc_thresholds.min_tiles_with_data)
        regional_result.print_report(qc_thresholds.min_tiles_with_data, qc_thresholds.max_tile_std_m)
        print("  (note: the analysis above groups by crop-TILE index — if two "
              "neighbouring tiles overlap on the same real cluster of points, they count as "
              "'independent' even though they are not. See the real spatial-cell analysis, "
              "further down, which is the one that decides the reliability of the registration.)")
        print()

        xy_tif_all, xy_las_all, tile_ids = feature_matching.pool_correspondences(
            tile_results, inliers_only=True)
        if len(xy_tif_all) < 8:
            raise RuntimeError(
                f"Only {len(xy_tif_all)} inlier correspondences were obtained in total: "
                f"insufficient to fit and validate a model with confidence. Check the "
                f"quality of the ground/path mask (Stage B) or increase the number of tiles.")

    # ---------------- Gross outlier rejection (GLOBAL, before fitting anything) ----------------
    print("=== GROSS OUTLIER REJECTION (over the whole pool, before fitting/validating) ===")
    rejection = model_fitting.reject_gross_outliers(
        xy_las_all, xy_tif_all, mad_thresh=outlier_mad_thresh,
        min_abs_threshold_m=outlier_min_abs_m, max_abs_threshold_m=outlier_max_abs_m)
    _cap_txt = (f", with an absolute cap of {outlier_max_abs_m:.2f} m"
                if outlier_max_abs_m is not None else "")
    print(f"  Rejection threshold: {rejection.threshold_used_m:.4f} m (median residual + "
          f"{outlier_mad_thresh:g}×MAD, with a floor of {outlier_min_abs_m:g} m{_cap_txt})")
    if rejection.n_total > 0 and rejection.n_rejected / rejection.n_total > 0.25:
        print(f"  WARNING: more than 25% of the pool has been rejected "
              f"({100*rejection.n_rejected/rejection.n_total:.1f}%). Such a high rejection "
              f"indicates that the threshold is very strict for the quality of the "
              f"correspondences, or that these are poor: the subsequent metrics are "
              f"computed only on what survives and must be interpreted with caution.")
    print(f"  Rejected: {rejection.n_rejected} / {rejection.n_total} "
          f"({100*rejection.n_rejected/rejection.n_total:.1f}%)")
    if rejection.n_rejected > 0:
        print(f"  Positions (TIF space) of the rejected ones (first 10):")
        for x, y in rejection.rejected_xy_tif[:10]:
            print(f"    x={x:.2f}, y={y:.2f}")
    xy_tif_all = xy_tif_all[rejection.keep_mask]
    xy_las_all = xy_las_all[rejection.keep_mask]
    tile_ids = tile_ids[rejection.keep_mask]
    print()

    # ---------------- REAL spatial consistency (by world cell, not by tile) ----------------
    spatial_cell_m = spatial_consistency_cell_m
    regional_spatial = regional_consistency.analyze_spatial(
        xy_tif_all, xy_las_all, cell_size_m=spatial_cell_m,
        min_points_per_cell=6, coverage_min_cells=qc_thresholds.min_tiles_with_data,
        consistency_max_std_m=qc_thresholds.max_tile_std_m)
    print(f"=== SPATIAL CONSISTENCY BY REAL CELL (cell={spatial_cell_m} m, "
          f"decorrelated from the crop tiles) ===")
    regional_spatial.print_report(qc_thresholds.min_tiles_with_data, qc_thresholds.max_tile_std_m)

    # ---------------- Model fitting and selection ----------------
    print("=== MODEL FITTING AND SELECTION (Stages 11-15) ===")
    train_mask, val_mask = model_fitting.train_val_split(
        xy_tif_all, xy_las_all, tile_ids, val_fraction=val_fraction, seed=seed)
    xy_tif_train, xy_las_train = xy_tif_all[train_mask], xy_las_all[train_mask]
    xy_tif_val, xy_las_val = xy_tif_all[val_mask], xy_las_all[val_mask]
    print(f"  Correspondences: {len(xy_tif_all)} total -> "
          f"{len(xy_tif_train)} training / {len(xy_tif_val)} validation")

    rng = np.random.default_rng(seed)
    candidates = []
    m_trans = model_fitting.fit_translation(xy_las_train, xy_tif_train)
    candidates.append(m_trans)
    m_rigid = model_fitting.fit_rigid_or_similarity(
        xy_las_train, xy_tif_train, allow_scale=False,
        ransac_thresh_px_m=ransac_thresh_m, rng=rng)
    candidates.append(m_rigid)
    m_sim = model_fitting.fit_rigid_or_similarity(
        xy_las_train, xy_tif_train, allow_scale=True,
        ransac_thresh_px_m=ransac_thresh_m, rng=rng)
    candidates.append(m_sim)
    try:
        m_aff = model_fitting.fit_affine(xy_las_train, xy_tif_train, ransac_thresh_px_m=ransac_thresh_m)
        candidates.append(m_aff)
    except RuntimeError as e:
        print(f"  WARNING: could not fit an affine model ({e}); continuing without it.")

    models_and_metrics = []
    print(f"  {'model':<12}{'dof':>4}{'dx(m)':>10}{'dy(m)':>10}{'rot(deg)':>10}"
          f"{'scale':>10}{'rmse_val(m)':>13}{'p95_val(m)':>12}")
    for m in candidates:
        metrics = model_fitting.evaluate(m, xy_las_val, xy_tif_val)
        models_and_metrics.append((m, metrics))
        print(f"  {m.name:<12}{m.n_dof:>4}{m.dx:>10.4f}{m.dy:>10.4f}{m.rotation_deg:>10.4f}"
              f"{m.scale:>10.5f}{metrics.rmse_m:>13.4f}{metrics.p95_m:>12.4f}")

    chosen_model, chosen_metrics, why = model_fitting.select_best_model(
        models_and_metrics, complexity_tolerance=1.10)
    print(f"  Selected model (rigid/affine): {chosen_model.name} ({why})")
    print()

    if viz_dir:
        visualization.plot_model_comparison(
            models_and_metrics, chosen_model.name,
            os.path.join(viz_dir, "06_comparacion_modelos.png"))

    if use_blob_correspondences and veg_mask_tif is not None and veg_mask_las is not None:
        boundary_tif = blob_matching.boundary_points_from_mask(veg_mask_tif)
        boundary_las = blob_matching.boundary_points_from_mask(veg_mask_las)
        tgt_pts = icp2d._skeleton_to_world_points(boundary_tif, fine_grid)
        src_pts_shifted = icp2d._skeleton_to_world_points(boundary_las, fine_grid)
        print(f"  (ICP cross-check using the OUTLINE of vegetation patches, not "
              f"path skeletons: {len(tgt_pts)} TIF points, {len(src_pts_shifted)} "
              f"LAS points -- same signal that was used to register.)")
    else:
        tgt_pts = icp2d._skeleton_to_world_points(tif_fine.skeleton, fine_grid)
        src_pts_shifted = icp2d._skeleton_to_world_points(las_fine.skeleton, fine_grid)
    src_pts_raw = src_pts_shifted - np.array([coarse_result.dx_m, coarse_result.dy_m])

    # ---------------- CPD (optional): automatically competes with the chosen model ----------------
    cpd_model = None
    cpd_metrics = None
    if try_cpd or apply_cpd:
        print("=== CPD (Coherent Point Drift) — NON-RIGID REFINEMENT ===")
        if not cpd_registration._HAS_PYCPD:
            print("  WARNING: the 'pycpd' library is not installed (pip install pycpd). "
                  "Skipped.")
        else:
            cpd_fit = cpd_registration.fit_cpd_refinement(
                tgt_pts, src_pts_raw, chosen_model,
                alpha=cpd_alpha, beta=cpd_beta, max_iterations=50,
                max_control_points=cpd_max_control_points)
            if cpd_fit is None:
                print("  Not enough skeleton points (minimum 30 in each source) "
                      "for a meaningful CPD fit. Skipped.")
            else:
                cpd_model, res_before, res_after, n_used = cpd_fit
                cpd_metrics = model_fitting.evaluate(cpd_model, xy_las_val, xy_tif_val)
                print(f"  Control points used: {n_used} "
                      f"(alpha={cpd_alpha}, beta={cpd_beta} m)")
                print(f"  Mean distance to the nearest neighbour — before CPD: {res_before:.4f} m, "
                      f"after: {res_after:.4f} m")
                print(f"  Evaluated on the SAME validation set as the model "
                      f"'{chosen_model.name}': RMSE={cpd_metrics.rmse_m:.4f} m "
                      f"(rigid/affine: {chosen_metrics.rmse_m:.4f} m), "
                      f"P95={cpd_metrics.p95_m:.4f} m (rigid/affine: {chosen_metrics.p95_m:.4f} m)")

                if viz_dir:
                    visualization.plot_model_comparison(
                        models_and_metrics + [(cpd_model, cpd_metrics)], chosen_model.name,
                        os.path.join(viz_dir, "09_comparacion_modelos_con_cpd.png"))
                    visualization.plot_cpd_deformation_extent(
                        cpd_model, fine_grid,
                        os.path.join(viz_dir, "17_alcance_real_de_cpd.png"))

                if apply_cpd:
                    # Explicit override: ALWAYS use CPD, without going through the
                    # tolerance comparison — for when the user wants to force it on purpose.
                    print(f"  --apply-cpd: CPD is used as the final model WITHOUT comparing "
                          f"tolerances (explicit user override).")
                    chosen_model, chosen_metrics = cpd_model, cpd_metrics
                else:
                    # Automatic competition with the SAME anti-overfitting rule that is already
                    # used among translation/rigid/similarity/affine: CPD (much more complex)
                    # only wins if it is CLEARLY better than the model already chosen, not for
                    # any marginal improvement that could be noise.
                    final_model, final_metrics, why2 = model_fitting.select_best_model(
                        [(chosen_model, chosen_metrics), (cpd_model, cpd_metrics)],
                        complexity_tolerance=1.10)
                    if final_model is cpd_model:
                        print(f"  -> CPD REPLACES '{chosen_model.name}': it improves the validation "
                              f"RMSE beyond the tolerance margin (25%) that is required "
                              f"of a more complex model to justify its use. CPD is adopted "
                              f"as the final model.")
                    else:
                        print(f"  -> CPD does NOT replace '{chosen_model.name}': its improvement (if "
                              f"any) does not exceed the tolerance margin against the added "
                              f"complexity — the simpler model is kept, to avoid "
                              f"overfitting to noise with few control points.")
                    chosen_model, chosen_metrics = final_model, final_metrics
        print()

    train_metrics = model_fitting.evaluate(chosen_model, xy_las_train, xy_tif_train)

    if viz_dir:
        pred_train = chosen_model.apply(xy_las_train)
        residuals_train_m = np.linalg.norm(pred_train - xy_tif_train, axis=1)
        pred_val = chosen_model.apply(xy_las_val)
        residuals_val_m = np.linalg.norm(pred_val - xy_tif_val, axis=1)
        visualization.plot_residual_histogram(
            residuals_train_m, residuals_val_m,
            os.path.join(viz_dir, "11_histograma_residuales.png"))

        pred_all = chosen_model.apply(np.vstack([xy_las_train, xy_las_val]))
        xy_tif_stacked = np.vstack([xy_tif_train, xy_tif_val])
        residuals_all_m = np.linalg.norm(pred_all - xy_tif_stacked, axis=1)
        visualization.plot_error_heatmap(
            xy_tif_stacked, residuals_all_m,
            os.path.join(viz_dir, "12_mapa_error_espacial.png"))

    # ---------------- ICP cross-check on skeletons ----------------
    # It is ALWAYS run on the FINAL model already decided (rigid/affine, or CPD if it won the
    # comparison above) — never on a provisional model that could later change.
    icp_signal_desc = ("OUTLINE OF VEGETATION PATCHES" if
                        (use_blob_correspondences and veg_mask_tif is not None) else
                        "PATH SKELETONS")
    print(f"=== INDEPENDENT CROSS-CHECK: ICP ON {icp_signal_desc} ===")
    print(f"  (validating the final model: '{chosen_model.name}')")
    src_pts_corrected = chosen_model.apply(src_pts_raw)
    icp_result = icp2d.run_icp_on_points(tgt_pts, src_pts_corrected,
                                          max_corr_dist_m=icp_default_max_corr_dist_m)
    icp_result_for_qc = icp_result
    if icp_result.converged:
        print(f"  ICP (default radius {icp_default_max_corr_dist_m} m) converged in "
              f"{icp_result.n_iterations} iterations, {icp_result.n_correspondences} "
              f"correspondences, RMSE={icp_result.residual_rmse_m:.4f} m")
        print(f"  Residual shift NOT explained by the main model: "
              f"dx={icp_result.extra_dx_m:+.4f} m, dy={icp_result.extra_dy_m:+.4f} m, "
              f"rot={icp_result.extra_rotation_deg:+.4f} degrees")

        print("  --- Sensitivity analysis to the matching radius (local minimum?) ---")
        print(f"  {'radius(m)':>10}{'n_corr':>12}{'rmse(m)':>10}{'extra_dx(m)':>13}"
              f"{'extra_dy(m)':>13}")
        sensitivity = icp2d.icp_sensitivity_analysis(tgt_pts, src_pts_corrected)
        for d, res in sensitivity:
            if res.converged:
                print(f"  {d:>10.2f}{res.n_correspondences:>12}{res.residual_rmse_m:>10.4f}"
                      f"{res.extra_dx_m:>13.4f}{res.extra_dy_m:>13.4f}")
            else:
                print(f"  {d:>10.2f}  (did not converge with this radius — too few neighbours inside)")

        dy_values = [res.extra_dy_m for _, res in sensitivity if res.converged]
        is_local_minimum = len(dy_values) >= 2 and (max(dy_values) - min(dy_values)) > 0.15
        if is_local_minimum:
            print("  WARNING: the ICP result varies substantially depending on the search "
                  "radius used — a sign of a possible local minimum (locking onto a parallel "
                  "path different from the real one), not of a genuine, stable discrepancy.")
            # We keep the result of the STRICTEST radius that still has
            # sufficient support (icp_min_corr_for_trust correspondences), instead of the
            # default lax result: it is the one that leaves the least room to lock onto
            # a wrong path, and it is still backed by a large sample.
            trustworthy = [(d, res) for d, res in sensitivity
                           if res.converged and res.n_correspondences >= icp_min_corr_for_trust]
            if trustworthy:
                chosen_d, icp_result_for_qc = min(trustworthy, key=lambda dr: dr[0])
                print(f"  -> For the quality report the result with radius="
                      f"{chosen_d} m is used ({icp_result_for_qc.n_correspondences} correspondences, "
                      f"sufficient support), not the one at {icp_default_max_corr_dist_m} m, "
                      f"precisely so as not to let the local minimum decide.")
            else:
                print(f"  WARNING: no stricter radius keeps "
                      f"{icp_min_corr_for_trust}+ correspondences; the default result is kept "
                      f"despite the risk of a local minimum (check "
                      f"05_icp_correspondencias.png manually).")
        else:
            print("  The result remains stable as the radius is narrowed: consistent with "
                  "a genuine correspondence, not with a local minimum.")

        if viz_dir:
            visualization.plot_icp_sensitivity(
                sensitivity, os.path.join(viz_dir, "07_sensibilidad_icp.png"))
    else:
        print("  ICP did not converge (insufficient or too scattered skeleton points); "
              "continuing without this cross-check.")
    print()

    # ---------------- Spatial consistency on the RESIDUAL after the final model ----------------
    # The raw per-cell shift (above) is blind to the rotation/scale that a similarity/affine model
    # already corrects, and its spread grows with the plot size. The QC criterion is therefore
    # evaluated on what the final model does NOT explain (qc_consistency_basis="residual", default);
    # "raw" reproduces the previous behaviour. Both are printed.
    regional_resid = regional_consistency.analyze_spatial(
        xy_tif_all, xy_las_all, cell_size_m=spatial_cell_m,
        min_points_per_cell=6, coverage_min_cells=qc_thresholds.min_tiles_with_data,
        consistency_max_std_m=qc_thresholds.max_tile_std_m, model=chosen_model)
    print(f"=== SPATIAL CONSISTENCY OF THE RESIDUAL AFTER THE FINAL MODEL "
          f"('{chosen_model.name}', cell={spatial_cell_m} m) ===")
    regional_resid.print_report(qc_thresholds.min_tiles_with_data, qc_thresholds.max_tile_std_m)
    regional_for_qc = regional_resid if qc_consistency_basis == "residual" else regional_spatial
    if viz_dir:
        # Per-cell shifts (raw and residual) and per-point residuals: the data behind the QC
        # threshold, so that it can be justified / re-evaluated without re-running the registration.
        try:
            import csv
            res_pts = np.hypot(*(xy_tif_all - chosen_model.apply(xy_las_all)).T)
            with open(os.path.join(viz_dir, "qc_cell_consistency.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["cell_row", "cell_col", "n_points", "raw_dx", "raw_dy", "resid_dx", "resid_dy"])
                raw_map = {(int(r), int(c)): (dx, dy) for r, c, dx, dy in zip(
                    regional_spatial.per_tile_row, regional_spatial.per_tile_col,
                    regional_spatial.per_tile_dx, regional_spatial.per_tile_dy)}
                for r, c, n, dx, dy in zip(regional_resid.per_tile_row, regional_resid.per_tile_col,
                                           regional_resid.per_tile_n_inliers,
                                           regional_resid.per_tile_dx, regional_resid.per_tile_dy):
                    rdx, rdy = raw_map.get((int(r), int(c)), (float("nan"), float("nan")))
                    w.writerow([int(r), int(c), int(n), f"{rdx:.5f}", f"{rdy:.5f}", f"{dx:.5f}", f"{dy:.5f}"])
            with open(os.path.join(viz_dir, "qc_point_residuals.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["x_tif", "y_tif", "resid_m"])
                for (x, y), rr in zip(xy_tif_all, res_pts):
                    w.writerow([f"{x:.3f}", f"{y:.3f}", f"{rr:.5f}"])
        except Exception as e:  # never let a diagnostic export stop the registration
            print(f"  (could not write qc_cell_consistency.csv / qc_point_residuals.csv: {e})")
    print(f"  (QC criterion evaluated on the '{qc_consistency_basis}' per-cell shift)")
    print()

    # ---------------- Stage 16: QC report ----------------
    report = qc_report_mod.build_and_evaluate(
        crs_equivalent=crs_result.crs_equivalent,
        coarse_dx_m=coarse_result.dx_m, coarse_dy_m=coarse_result.dy_m,
        fitted_model=chosen_model, val_metrics=chosen_metrics,
        n_correspondences_total=len(xy_tif_all), gsd_m=fine_gsd,
        regional_consistency=regional_for_qc, icp_result=icp_result_for_qc,
        thresholds=qc_thresholds, icp_crosscheck_mode=icp_crosscheck_mode)
    report.rmse_train_m = train_metrics.rmse_m
    report.print_report()

    if viz_dir:
        visualization.plot_qc_summary(report, os.path.join(viz_dir, "08_resumen_calidad.png"))

    # ---------------- GO / NO-GO decision ----------------
    # It is decided HERE which model will really be applied (chosen_model if the
    # registration is reliable or forced with --force; identity if --skip-correction)
    # BEFORE generating the visualisations — so "01_despues.png" always shows
    # the REAL position that the output LAS will have, never that of a model
    # that in the end was not applied.
    should_abort = not report.reliable and not force and not skip_correction

    applied_model = chosen_model
    skip_correction_reason = None
    if not should_abort and not report.reliable and force:
        print("WARNING: --force activated. Continuing even though the registration is NOT considered "
              "reliable according to the quality-control thresholds. The results must "
              "be reviewed manually with special care.")

    if not should_abort and skip_correction:
        print("=== 'NO CORRECTION' OPTION ACTIVATED (--skip-correction) ===")
        print(f"The automatic registration found a model ('{chosen_model.name}', "
              f"dx={chosen_model.dx:+.3f} m, dy={chosen_model.dy:+.3f} m) but the quality control "
              f"considers it NOT reliable (val RMSE={report.rmse_val_m:.3f} m; "
              f"see reasons above). Instead of applying that rejected model (which --force would do) "
              f"or aborting, NDVI is assigned using the NOMINAL position of the LAS, WITHOUT "
              f"ANY geometric correction: not a millimetre of X,Y is moved. This decision "
              f"was taken explicitly by the user after visually checking that the "
              f"rejected model worsened, rather than improved, the visual match with the TIF.")
        identity_matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        applied_model = model_fitting.FittedModel(
            name="identidad_sin_correccion", n_dof=0, matrix=identity_matrix,
            dx=0.0, dy=0.0, rotation_deg=0.0, scale=1.0,
            n_train_inliers=0, n_train_total=0)
        skip_correction_reason = (
            f"Automatic registration evaluated and rejected by the quality control "
            f"(model '{chosen_model.name}': dx={chosen_model.dx:.4f} m, "
            f"dy={chosen_model.dy:.4f} m, RMSE_val={report.rmse_val_m:.4f} m, "
            f"n_inliers={chosen_model.n_train_inliers}). Visually verified that applying "
            f"that correction moved the cloud away from the correct position instead of closer. "
            f"It is decided to assign NDVI on the NOMINAL position of the LAS, without any "
            f"additional geometric correction, under the responsibility of the user."
        )
        print()

    # ---------------- Stage 17: visualisations ----------------
    # Note: if should_abort=True (without --force or --skip-correction), applied_model
    # remains chosen_model (the rejected candidate) — so "01_despues.png"
    # shows you why it was rejected, which is exactly what you need to see in that case.
    if viz_dir:
        print(f"Generating control visualisations in: {viz_dir}")
        las_pts_raw = src_pts_raw
        las_pts_applied = applied_model.apply(src_pts_raw)
        cols_before, rows_before = fine_grid.world_to_pixel(las_pts_raw[:, 0], las_pts_raw[:, 1])
        cols_after, rows_after = fine_grid.world_to_pixel(las_pts_applied[:, 0], las_pts_applied[:, 1])
        visualization.plot_before_after(
            tif_fine.ndvi, tif_fine.valid,
            np.stack([cols_before, rows_before], axis=1),
            np.stack([cols_after, rows_after], axis=1),
            os.path.join(viz_dir, "01_antes.png"), os.path.join(viz_dir, "01_despues.png"))

        xy_las_val_transformed = chosen_model.apply(xy_las_val)
        visualization.plot_residuals(xy_tif_val, xy_las_val_transformed,
                                      os.path.join(viz_dir, "02_residuales.png"))

        all_inlier_mask_for_plot = np.ones(len(xy_tif_all), dtype=bool)  # these are already only inliers
        visualization.plot_control_points(tif_fine.ndvi, tif_fine.valid, fine_grid,
                                           xy_tif_all, all_inlier_mask_for_plot,
                                           os.path.join(viz_dir, "03_puntos_control.png"))

        visualization.plot_tile_consistency(regional_spatial,
                                             os.path.join(viz_dir, "04_consistencia_teselas.png"))

        if icp_result.converged and icp_result.matched_src is not None \
                and len(icp_result.matched_src) > 0:
            visualization.plot_icp_correspondences(
                tif_fine.ndvi, tif_fine.valid, fine_grid,
                icp_result.matched_src, icp_result.matched_tgt,
                os.path.join(viz_dir, "05_icp_correspondencias.png"))
        print()

    if should_abort:
        print("!!! REGISTRATION NOT CONSIDERED RELIABLE. Stopping BEFORE assigning NDVI. !!!")
        print("Review the control visualisations and the reasons listed above.")
        print("If you still want to continue under your own responsibility, run with --force, or "
              "--skip-correction if you prefer to assign NDVI on the nominal position of the LAS "
              "WITHOUT applying any automatic geometric correction (an option different from "
              "--force: here the rejected model is NOT used, identity is used).")
        return {"status": "aborted", "qc_report": report}

    # ---------------- Stages 18-21: apply transform + fusion ----------------
    print("=== APPLYING TRANSFORMATION AND FUSING NDVI ONTO THE COMPLETE LAS ===")
    fusion_stats = apply_fusion.apply_transform_and_fuse(
        las_path=las_path, tif_path=tif_path, out_path=out_path,
        fitted_model=applied_model, qc_report=report, campo=campo, banda=banda,
        valor_invalido=valor_invalido, interpolation=interpolation,
        bake_transform_into_xy=bake_transform_into_xy, viz_dir=viz_dir,
        registration_metadata_extra={
            "coarse_dx_m": coarse_result.dx_m, "coarse_dy_m": coarse_result.dy_m,
            "fine_gsd_m": fine_gsd, "coarse_gsd_m": coarse_gsd,
            "chosen_density_polarity": chosen_polarity,
            "n_tiles_x": n_tiles_x, "n_tiles_y": n_tiles_y,
            "skip_correction": skip_correction,
            "skip_correction_reason": skip_correction_reason,
            "rejected_model_name": chosen_model.name if skip_correction else None,
            "rejected_model_dx_m": chosen_model.dx if skip_correction else None,
            "rejected_model_dy_m": chosen_model.dy if skip_correction else None,
            "cpd_applied": bool(chosen_model.name == "cpd_no_rigido" and not skip_correction),
            "cpd_alpha": cpd_alpha if try_cpd or apply_cpd else None,
            "cpd_beta": cpd_beta if try_cpd or apply_cpd else None,
        })

    # ---------------- Multispectral bands (registered with the NDVI) ----------------
    ms_stats = None
    if multispectral_bands:
        print()
        print("=== ADDING THE MULTISPECTRAL BANDS TO THE LAS (same corrected position as the NDVI) ===")
        if not bake_transform_into_xy:
            print("  WARNING: with --keep-original-xy the X,Y coordinates of the LAS are NOT corrected, "
                  "so sampling the bands at that position would not be consistent with the NDVI. "
                  "The bands are not added.")
        else:
            try:
                ms_stats = band_fusion.add_bands_to_las(
                    out_path, multispectral_bands, interpolation=interpolation,
                    valor_invalido=valor_invalido, ref_tif=tif_path, ndvi_field=campo)
            except Exception as e:
                print(f"  WARNING: the bands could not be added: {e}")
                print("  The LAS with the NDVI has already been written and has not been modified.")

    all_models_fusion_stats = {}
    if export_all_models:
        print()
        print("=== --export-all-models: FUSING THE COMPLETE LAS WITH EACH CANDIDATE MODEL ===")
        print("A complete point cloud is written for EACH evaluated model (translation, "
              "rigid, similarity, affine, and CPD if it was computed) — not only with the chosen model. "
              "Each file receives the NDVI corresponding to the position that THAT specific model "
              "predicts for each point; it serves to compare the 5 clouds visually with each other, it is not "
              "a recommendation of which to use. The file given in --out remains the "
              "OFFICIAL result (that of the model actually chosen/applied above).")

        candidates_to_export = list(models_and_metrics)  # copy: (model, metrics) x 4
        if cpd_model is not None:
            candidates_to_export.append((cpd_model, cpd_metrics))

        out_base, out_ext = os.path.splitext(out_path)
        for m, metrics in candidates_to_export:
            variant_out_path = f"{out_base}__modelo_{m.name}{out_ext}"
            print(f"\n  --- Model '{m.name}' -> {variant_out_path} ---")
            print(f"      dx={m.dx:+.4f} m, dy={m.dy:+.4f} m, rot={m.rotation_deg:+.4f}°, "
                  f"scale={m.scale:.5f} | val RMSE={metrics.rmse_m:.4f} m, "
                  f"val P95={metrics.p95_m:.4f} m"
                  + (" [THIS IS THE CHOSEN MODEL]" if m.name == chosen_model.name else ""))
            try:
                stats_m = apply_fusion.apply_transform_and_fuse(
                    las_path=las_path, tif_path=tif_path, out_path=variant_out_path,
                    fitted_model=m, qc_report=report, campo=campo, banda=banda,
                    valor_invalido=valor_invalido, interpolation=interpolation,
                    bake_transform_into_xy=bake_transform_into_xy,
                    registration_metadata_extra={
                        "coarse_dx_m": coarse_result.dx_m, "coarse_dy_m": coarse_result.dy_m,
                        "fine_gsd_m": fine_gsd, "coarse_gsd_m": coarse_gsd,
                        "chosen_density_polarity": chosen_polarity,
                        "n_tiles_x": n_tiles_x, "n_tiles_y": n_tiles_y,
                        "es_parte_de_export_all_models": True,
                        "modelo_de_esta_nube_concreta": m.name,
                        "es_el_modelo_oficialmente_elegido": bool(m.name == chosen_model.name),
                        "rmse_val_de_este_modelo_m": metrics.rmse_m,
                        "p95_val_de_este_modelo_m": metrics.p95_m,
                    })
                all_models_fusion_stats[m.name] = stats_m
            except Exception as e:
                print(f"      WARNING: could not write the cloud for '{m.name}': {e}")

        if viz_dir:
            visualization.plot_all_models_grid(
                tif_fine.ndvi, tif_fine.valid, fine_grid, src_pts_raw,
                candidates_to_export, chosen_model.name,
                os.path.join(viz_dir, "10_comparacion_visual_todos_los_modelos.png"))

    return {"status": "ok", "qc_report": report, "fusion_stats": fusion_stats,
            "model": applied_model, "all_models_fusion_stats": all_models_fusion_stats,
            "multispectral_stats": ms_stats}


def _build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tif", required=True)
    p.add_argument("--las", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--viz-dir", default=None)
    p.add_argument("--campo", default="raster_value")
    p.add_argument("--banda", type=int, default=1)
    p.add_argument("--valor-invalido", type=float, default=-9999.0)
    p.add_argument("--interpolacion", choices=["bilinear", "nearest"], default="bilinear")
    p.add_argument("--coarse-gsd", type=float, default=0.4)
    p.add_argument("--coarse-search-margin", type=float, default=20.0)
    p.add_argument("--coarse-min-confidence", type=float, default=0.5,
                   help="If the confidence of the coarse registration (phase + exhaustive search) does not "
                        "reach this threshold, the shift found is discarded and "
                        "Stage D/E starts from the ORIGINAL position of the LAS, instead of "
                        "carrying a doubtful shift into all the following stages. "
                        "Calibrated with real data: pre-burn (works) gave 0.72; post-burn "
                        "(does not work) gave 0.25-0.44 in several attempts — 0.5 separates both cases.")
    p.add_argument("--fine-gsd", type=float, default=0.08)
    p.add_argument("--detector", choices=["akaze", "orb"], default="akaze",
                   help="Feature detector for the tile matching. 'akaze' (default, "
                        "historical behaviour) automatically falls back to ORB if the OpenCV build "
                        "does not include AKAZE (e.g. OpenCV 5.x). Use 'orb' to force ORB and "
                        "obtain the same detector with any OpenCV version (reproducibility).")
    p.add_argument("--n-tiles-x", type=int, default=4)
    p.add_argument("--n-tiles-y", type=int, default=4)
    p.add_argument("--qc-consistency-basis", choices=["residual", "raw"], default="residual",
                   help="Shift on which the spatial-consistency QC criterion is evaluated: 'residual' "
                        "(default) = what the final model does not explain; 'raw' = shift before any model "
                        "(previous behaviour).")
    p.add_argument("--spatial-consistency-cell", type=float, default=15.0,
                   help="Cell size (m) to check real spatial consistency, "
                        "independent of the tile cropping. It must be noticeably smaller "
                        "than the size of a tile for it to provide real information.")
    p.add_argument("--icp-max-corr-dist", type=float, default=1.0,
                   help="Default nearest-neighbour matching radius (m) of the ICP. "
                        "In plots with a highly branched path network, a large radius can "
                        "lock onto a wrong parallel path (local minimum) — the "
                        "pipeline detects this automatically with a sensitivity analysis "
                        "and uses a stricter radius for the quality decision if needed.")
    p.add_argument("--icp-min-corr-for-trust", type=int, default=300,
                   help="Minimum number of correspondences that the ICP must retain at a "
                        "stricter radius for that result to be considered reliable instead of "
                        "the default-radius one.")
    p.add_argument("--try-cpd", action="store_true",
                   help="Run CPD (Coherent Point Drift) as a NON-RIGID refinement "
                        "on the complete path skeletons (not discrete "
                        "correspondences), starting from the rigid/affine model already chosen. It competes "
                        "AUTOMATICALLY against that model with the same anti-overfitting rule "
                        "that already separates translation/rigid/similarity/affine (the simplest that "
                        "is within 25%% of the best RMSE): if CPD does not clearly improve, "
                        "it is NOT used. Everything is printed, it is never a silent replacement.")
    p.add_argument("--apply-cpd", action="store_true",
                   help="Force the use of CPD as the final model WITHOUT going through the automatic "
                        "comparison of --try-cpd (it activates it anyway). Use it only if "
                        "you want CPD on purpose, whatever happens in the comparison.")
    p.add_argument("--cpd-alpha", type=float, default=2.0,
                   help="CPD regularisation parameter (higher = smoother/more rigid "
                        "deformation; lower = fits each point more closely, higher risk of "
                        "overfitting).")
    p.add_argument("--cpd-beta", type=float, default=2.0,
                   help="Width (m) of the CPD Gaussian coherence kernel — controls the "
                        "reach of the influence of each control point on its neighbours.")
    p.add_argument("--cpd-max-control-points", type=int, default=3000,
                   help="Maximum number of skeleton points used as control points in the "
                        "CPD fit (more points = more precise but much slower, O(M²) per "
                        "iteration).")
    p.add_argument("--assume-las-crs", default=None,
                   help="CRS to assume for the LAS (e.g. EPSG:32630) when the file itself "
                        "declares none in its VLRs. You must confirm yourself that it is "
                        "correct: the program cannot verify it on its own.")
    p.add_argument("--allow-crs-mismatch", action="store_true",
                   help="Continue even if the LAS declares a CRS that pyproj does not consider "
                        "equivalent to that of the TIF (e.g. ETRS89 vs WGS84 — typical difference "
                        "~0.5-1 m in Spain). The feature-based registration will absorb the "
                        "resulting shift as part of the fitted translation. Unlike "
                        "--force, it does NOT disable the rest of the quality controls.")
    p.add_argument("--tif-threshold-mode", choices=["otsu", "percentile", "multiotsu3_middle"],
                   default="otsu",
                   help="How the TIF NDVI is thresholded for the ground/path mask. "
                        "'otsu' (default) separates the two dominant modes — it works well "
                        "in pre-burn. 'percentile' keeps the lowest X%% of NDVI of the "
                        "whole scene — it may work better in post-burn, where Otsu tends to "
                        "separate burnt/not-burnt instead of path/vegetation. Explore the "
                        "value with the diagnostic notebook before fixing it.")
    p.add_argument("--tif-percentile", type=float, default=15.0,
                   help="Percentile to use if --tif-threshold-mode percentile.")
    p.add_argument("--las-threshold-mode", choices=["otsu", "percentile", "multiotsu3_middle"],
                   default="otsu",
                   help="Same as --tif-threshold-mode but for the colour signal of the LAS.")
    p.add_argument("--las-percentile", type=float, default=15.0,
                   help="Percentile to use if --las-threshold-mode percentile.")
    p.add_argument("--las-signal", choices=["greenness", "warmth"], default="greenness",
                   help="Colour signal of the LAS: 'greenness' G/(R+G+B) (default, validated "
                        "in pre-burn) or 'warmth' R-B (validated by the user in post-burn, "
                        "it survives better on burnt vegetation). Do NOT change this in pre-burn.")
    p.add_argument("--tif-max-half-width-m", type=float, default=None,
                   help="Thickness filter (real METRES) for the TIF: discards patches wider "
                        "than this (radius), even if they touch a real path. It is converted "
                        "internally to pixels with the gsd of the active stage. "
                        "None = disabled (default).")
    p.add_argument("--las-max-half-width-m", type=float, default=None,
                   help="Same as --tif-max-half-width-m but for the LAS.")
    p.add_argument("--tif-shape-filter", choices=["loose", "strict"], default="loose",
                   help="Shape filter to keep 'path-like' components of the TIF. "
                        "'loose' (default): elongation OR low solidity — the one that was already there, "
                        "unchanged, so as not to alter the result already validated in pre-burn. "
                        "'strict': area + length + solidity + extent, ALL at once — more "
                        "demanding, the logic the user validated in their own path-extraction "
                        "script; intended to discard burn-texture patches that 'loose' lets "
                        "through in post-burn.")
    p.add_argument("--las-shape-filter", choices=["loose", "strict"], default="loose",
                   help="Same as --tif-shape-filter but for the LAS.")
    p.add_argument("--shape-min-length-m", type=float, default=10.0,
                   help="Minimum length (metres) of the major axis of a component to count "
                        "as a 'path' in 'strict' mode. Applied equally to TIF and LAS.")
    p.add_argument("--shape-solidity-max", type=float, default=0.5,
                   help="Maximum solidity (real area / convex hull area) allowed in "
                        "'strict' mode. Lower = demands more branched/irregular path-like "
                        "shapes, not compact patches.")
    p.add_argument("--shape-extent-max", type=float, default=0.15,
                   help="Maximum 'extent' (real area / bounding-box area) allowed in "
                        "'strict' mode. Lower = demands thinner shapes within their bounding "
                        "box, typical of a linear path stroke.")
    p.add_argument("--use-blob-correspondences", action="store_true",
                   help="Instead of ORB by tiles (Stage D/E), look for COMPACT patches of "
                        "high NDVI/greenness (surviving vegetation inside a burnt area) and "
                        "match them by geometric pattern between points, without depending on "
                        "path texture. Intended for post-burn scenes where ORB does not "
                        "find enough reliable structure.")
    p.add_argument("--blob-min-area-m2", type=float, default=1.0)
    p.add_argument("--blob-max-area-m2", type=float, default=400.0)
    p.add_argument("--blob-min-solidity", type=float, default=0.6)
    p.add_argument("--blob-max-eccentricity", type=float, default=0.9)
    p.add_argument("--blob-distance-tolerance-m", type=float, default=3.0,
                   help="How much the distance between a pair of TIF patches and its "
                        "candidate in the LAS may differ, in metres, to propose them as a "
                        "geometric matching hypothesis.")
    p.add_argument("--blob-k-neighbors", type=int, default=8,
                   help="With how many nearest neighbours (within its own set) each candidate "
                        "patch is paired to form geometric hypotheses, instead of "
                        "trying ALL possible pairs (intractable with hundreds of "
                        "candidates: with 300x250 candidates, all-against-all is ~1,400 "
                        "million combinations). Raising this value tries more distant pairs "
                        "(more chance of finding more correspondences) at the cost of much "
                        "more computing time — the pipeline prints a time estimate "
                        "before starting.")
    p.add_argument("--icp-crosscheck-mode", choices=["required", "informational"],
                   default="required",
                   help="'required' (default): if the ICP converges and disagrees with the main "
                        "model, it counts as a reason for rejection. 'informational': it is still "
                        "computed and printed, but NEVER blocks reliability — useful with "
                        "--use-blob-correspondences, where the ICP compares 'path' "
                        "skeletons (a signal different from the blobs) that may be degenerate "
                        "in post-burn without that saying anything about the real quality of "
                        "the blob-based registration.")
    p.add_argument("--export-all-models", action="store_true",
                   help="In addition to writing the final LAS with the chosen model (--out), "
                        "fuses and writes a COMPLETE point cloud for EACH candidate "
                        "model evaluated (translation, rigid, similarity, affine, and CPD if it was "
                        "computed with --try-cpd/--apply-cpd) — one file per model, with "
                        "suffix '__modelo_<name>' in the name. Intended for visually comparing "
                        "the clouds resulting from each model, not just their numbers. "
                        "Warning: it writes several complete clouds (one per model), takes "
                        "proportionally longer and uses more disk space.")
    p.add_argument("--force", action="store_true",
                   help="Continue and apply NDVI even if the quality control does not consider "
                        "the registration reliable. Use with caution.")
    p.add_argument("--skip-correction", action="store_true",
                   help="When the registration is not considered reliable, assign NDVI on the "
                        "NOMINAL position of the LAS (identity, without any geometric "
                        "correction) instead of applying the rejected model. Different from "
                        "--force: here the model that failed the quality control is NOT used. "
                        "It is documented in the metadata VLR of the output LAS.")
    p.add_argument("--keep-original-xy", action="store_true",
                   help="Option B: do not overwrite the X,Y of the output LAS with the corrected "
                        "position (by default it is overwritten: Option A). Z is never modified "
                        "in any case.")
    for _k, _label in (("blue", "blue"), ("green", "green"), ("red", "red"),
                       ("rededge", "red edge"), ("nir", "nir")):
        p.add_argument(f"--ms-{_k}", default=None,
                       help=f"GeoTIFF of the {_label} band. If any band is given "
                            f"(--ms-blue, --ms-green, --ms-red, --ms-rededge, --ms-nir), after "
                            f"registering and fusing the NDVI they are added to the output LAS as "
                            f"extra dimensions (ms_blue, ms_green, ms_red, ms_rededge, ms_nir), "
                            f"sampled at the same already corrected position as the NDVI. The "
                            f"registration is still computed ONLY with the NDVI (--tif).")
    p.add_argument("--max-tile-std-m", type=float, default=None,
                help="QC threshold for spatial consistency between regions (m). "
                    "By default that of QCThresholds (0.05 m).")
    p.add_argument("--outlier-mad-thresh", type=float, default=5.0,
                   help="Number of MADs above the median of residuals for the rejection of gross "
                        "outliers (default 5.0).")
    p.add_argument("--outlier-min-abs-m", type=float, default=1.0,
                   help="Absolute floor (m) of the outlier rejection threshold (default 1.0).")
    p.add_argument("--outlier-max-abs-m", type=float, default=None,
                   help="Absolute cap (m) of the outlier rejection threshold. By default "
                        "no cap (previous behaviour).")
    return p


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)
    import dataclasses
    qc_thr = qc_report_mod.QCThresholds()
    if args.max_tile_std_m is not None:
        qc_thr = dataclasses.replace(qc_thr, max_tile_std_m=args.max_tile_std_m)
    result = run_pipeline(
        tif_path=args.tif, las_path=args.las, out_path=args.out, viz_dir=args.viz_dir,
        coarse_gsd=args.coarse_gsd, coarse_search_margin_m=args.coarse_search_margin,
        coarse_min_confidence_to_trust=args.coarse_min_confidence,
        fine_gsd=args.fine_gsd, detector_name=args.detector,
        n_tiles_x=args.n_tiles_x, n_tiles_y=args.n_tiles_y,
        spatial_consistency_cell_m=args.spatial_consistency_cell,
        qc_consistency_basis=args.qc_consistency_basis,
        icp_default_max_corr_dist_m=args.icp_max_corr_dist,
        icp_min_corr_for_trust=args.icp_min_corr_for_trust,
        try_cpd=args.try_cpd, apply_cpd=args.apply_cpd,
        cpd_alpha=args.cpd_alpha, cpd_beta=args.cpd_beta,
        cpd_max_control_points=args.cpd_max_control_points,
        campo=args.campo, banda=args.banda, valor_invalido=args.valor_invalido,
        interpolation=args.interpolacion, force=args.force,
        skip_correction=args.skip_correction,
        assume_las_crs=args.assume_las_crs,
        allow_crs_mismatch=args.allow_crs_mismatch,
        tif_threshold_mode=args.tif_threshold_mode, tif_percentile=args.tif_percentile,
        las_threshold_mode=args.las_threshold_mode, las_percentile=args.las_percentile,
        las_signal=args.las_signal,
        tif_max_half_width_m=args.tif_max_half_width_m,
        las_max_half_width_m=args.las_max_half_width_m,
        tif_shape_filter_mode=args.tif_shape_filter,
        las_shape_filter_mode=args.las_shape_filter,
        shape_min_length_m=args.shape_min_length_m,
        shape_solidity_max=args.shape_solidity_max,
        shape_extent_max=args.shape_extent_max,
        use_blob_correspondences=args.use_blob_correspondences,
        blob_min_area_m2=args.blob_min_area_m2, blob_max_area_m2=args.blob_max_area_m2,
        blob_min_solidity=args.blob_min_solidity,
        blob_max_eccentricity=args.blob_max_eccentricity,
        blob_distance_tolerance_m=args.blob_distance_tolerance_m,
        blob_k_neighbors=args.blob_k_neighbors,
        icp_crosscheck_mode=args.icp_crosscheck_mode,
        export_all_models=args.export_all_models,
        outlier_mad_thresh=args.outlier_mad_thresh,
        outlier_min_abs_m=args.outlier_min_abs_m,
        outlier_max_abs_m=args.outlier_max_abs_m,
        qc_thresholds=qc_thr,
        bake_transform_into_xy=not args.keep_original_xy,
        multispectral_bands={k: getattr(args, f"ms_{k}")
                             for k in ("blue", "green", "red", "rededge", "nir")
                             if getattr(args, f"ms_{k}")} or None,
    )
    if result["status"] == "aborted":
        sys.exit(2)


if __name__ == "__main__":
    main()
