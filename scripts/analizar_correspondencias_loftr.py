"""
analizar_correspondencias_loftr.py

Follow-up script to loftr_diagnostic.py: loads the correspondences
that were already saved in the .npy and applies to them EXACTLY the same
fitting + validation logic used by the main pipeline (train/val split,
RANSAC, translation/rigid/similarity) — to give an objective RMSE instead
of "by eye, it looks like yes/no".

Usage:
    python analizar_correspondencias_loftr.py --npy diagnostico_loftr/correspondencias_mundo.npy
"""
from __future__ import annotations

import argparse

import numpy as np

from tif_las_registration import model_fitting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npy", required=True)
    parser.add_argument("--confianza-min", type=float, default=0.3)
    args = parser.parse_args()

    data = np.load(args.npy, allow_pickle=True).item()
    xy_tif = data["xy_tif"]
    xy_las = data["xy_las"]
    conf = data["confianza"]

    mask = conf >= args.confianza_min
    xy_tif = xy_tif[mask]
    xy_las = xy_las[mask]
    print(f"Correspondences with confidence >= {args.confianza_min}: {len(xy_tif)}")

    if len(xy_tif) < 8:
        print("Too few correspondences for a meaningful fit. Aborting.")
        return

    # Gross outlier rejection, as in the main pipeline
    rejection = model_fitting.reject_gross_outliers(xy_las, xy_tif)
    print(f"Rejected as gross outliers: {rejection.n_rejected} / {rejection.n_total} "
          f"(threshold: {rejection.threshold_used_m:.2f} m)")
    xy_tif = xy_tif[rejection.keep_mask]
    xy_las = xy_las[rejection.keep_mask]
    print(f"Correspondences after cleaning: {len(xy_tif)}")

    if len(xy_tif) < 8:
        print("Too few correspondences after outlier rejection. Aborting.")
        return

    # Simple train/val split (random, 70/30 -- there are no tiles to stratify here)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(xy_tif))
    n_val = max(1, int(round(len(xy_tif) * 0.3)))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    xy_tif_train, xy_las_train = xy_tif[train_idx], xy_las[train_idx]
    xy_tif_val, xy_las_val = xy_tif[val_idx], xy_las[val_idx]
    print(f"Training: {len(xy_tif_train)} | Validation: {len(xy_tif_val)}")
    print()

    ransac_thresh_m = 2.0  # generous: LoFTR works at a coarser resolution than ORB here
    candidates = []
    candidates.append(model_fitting.fit_translation(xy_las_train, xy_tif_train))
    candidates.append(model_fitting.fit_rigid_or_similarity(
        xy_las_train, xy_tif_train, allow_scale=False, ransac_thresh_px_m=ransac_thresh_m))
    candidates.append(model_fitting.fit_rigid_or_similarity(
        xy_las_train, xy_tif_train, allow_scale=True, ransac_thresh_px_m=ransac_thresh_m))
    try:
        candidates.append(model_fitting.fit_affine(
            xy_las_train, xy_tif_train, ransac_thresh_px_m=ransac_thresh_m))
    except RuntimeError as e:
        print(f"(could not fit the affine model: {e})")

    print(f"{'model':<12}{'dof':>4}{'dx(m)':>10}{'dy(m)':>10}{'rot(deg)':>10}"
          f"{'scale':>10}{'rmse_val(m)':>13}{'p95_val(m)':>12}")
    for m in candidates:
        metrics = model_fitting.evaluate(m, xy_las_val, xy_tif_val)
        print(f"{m.name:<12}{m.n_dof:>4}{m.dx:>10.4f}{m.dy:>10.4f}{m.rotation_deg:>10.4f}"
              f"{m.scale:>10.5f}{metrics.rmse_m:>13.4f}{metrics.p95_m:>12.4f}")

    print()
    print("=== HOW TO READ THIS ===")
    print("If the validation RMSE is on the order of tens of metres (as we already saw with")
    print("ORB), LoFTR is not contributing anything better: the points that seemed to match by")
    print("eye were, for the most part, matches with no real correspondence.")
    print("If the RMSE drops to 1-2 m or less, there IS a real improvement and it is worth")
    print("properly integrating LoFTR into the main pipeline.")


if __name__ == "__main__":
    main()
