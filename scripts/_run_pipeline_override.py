#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Launcher used ONLY by scripts/param_sweep.py (presets min_area_px, ransac_px, tile_overlap, orb_nfeatures, split_seed, val_fraction).

Some parameters are default arguments (or literals of the ORB detector) that are not exposed on the command line:
the minimum component size (30 px), the per-tile RANSAC tolerance (4 px), the tile overlap (40 px) and the maximum
number of ORB keypoints (6000), the random seed (0) and the validation fraction (0.3). To study their effect WITHOUT touching the pipeline code, this launcher changes them
in memory (from the environment variables SWEEP_MIN_AREA_PX, SWEEP_RANSAC_PX, SWEEP_TILE_OVERLAP_PX and
SWEEP_ORB_NFEATURES, SWEEP_SEED and SWEEP_VAL_FRACTION) and then runs the normal pipeline `main()` with the arguments it receives. With the variables
unset it behaves exactly like `python -m tif_las_registration.pipeline`.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def set_default(func, name, value):
    """Change the default value of the parameter `name` of `func` (in memory)."""
    code = func.__code__
    names = list(code.co_varnames[:code.co_argcount])
    defaults = list(func.__defaults__ or ())
    first_default = len(names) - len(defaults)
    if name not in names or names.index(name) < first_default:
        raise ValueError(f"{func.__name__} has no default parameter called {name!r}")
    defaults[names.index(name) - first_default] = value
    func.__defaults__ = tuple(defaults)


def patch_orb_nfeatures(feature_matching, n):
    """Replace (in memory) the ORB detector factory by an identical one with `nfeatures=n`."""
    import cv2
    original = feature_matching._make_detector

    def _make_detector(detector_name, akaze_threshold=0.001):
        if detector_name == "akaze" and feature_matching._HAS_AKAZE:
            return original(detector_name, akaze_threshold)
        return cv2.ORB_create(nfeatures=n, fastThreshold=10, edgeThreshold=15)

    feature_matching._make_detector = _make_detector


def main(argv=None):
    sys.path.insert(0, os.path.dirname(HERE))
    from tif_las_registration import pipeline, tif_representations, las_representations, feature_matching
    v = os.environ.get("SWEEP_MIN_AREA_PX")
    if v:
        n = int(v)
        set_default(tif_representations.build_tif_structural_representation, "min_component_area_px", n)
        set_default(las_representations.build_las_structural_representation, "min_component_area_px", n)
        print(f"[override] minimum component size = {n} px (default of the code: 30 px)", flush=True)
    v = os.environ.get("SWEEP_RANSAC_PX")
    if v:
        set_default(pipeline.run_pipeline, "ransac_thresh_px_fine", float(v))
        print(f"[override] per-tile RANSAC tolerance = {float(v):g} px (default of the code: 4 px)", flush=True)
    v = os.environ.get("SWEEP_TILE_OVERLAP_PX")
    if v:
        set_default(feature_matching.match_all_tiles, "tile_overlap_px", int(v))
        print(f"[override] tile overlap = {int(v)} px (default of the code: 40 px)", flush=True)
    v = os.environ.get("SWEEP_ORB_NFEATURES")
    if v:
        patch_orb_nfeatures(feature_matching, int(v))
        print(f"[override] maximum ORB keypoints per image = {int(v)} (default of the code: 6000)", flush=True)
    v = os.environ.get("SWEEP_SEED")
    if v:
        set_default(pipeline.run_pipeline, "seed", int(v))
        print(f"[override] random seed = {int(v)} (default of the code: 0)", flush=True)
    v = os.environ.get("SWEEP_VAL_FRACTION")
    if v:
        set_default(pipeline.run_pipeline, "val_fraction", float(v))
        print(f"[override] validation fraction = {float(v):g} (default of the code: 0.3)", flush=True)
    pipeline.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    main()
