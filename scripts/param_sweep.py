#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Short, documented parameter sweeps for ONE campaign, to justify an empirical choice of a parameter value.

Each variant runs the full pipeline (same inputs, same seed, same base options) changing ONLY the
parameter under study; the console log of every run is kept and parsed into one comparison table
(CSV + printed). The fused LAS of each run is evaluated with the independent offset sweep of
`run_combos.fusion_diag` (+-1 m, 0.1 m step, Pearson correlation between the NDVI raster and the
cloud's own RGB greenness, which does not use the registration) and then deleted unless --keep-las.

Presets
  fine_gsd       Fine registration grid. Variants: --gsd-list (default 0.05,0.07,0.09,0.12).
                 Everything else is the default of the pipeline (including its shape filter).
  coarse_gsd     Coarse grid. Variants: --coarse-list (default 0.2,0.4,0.8).
                 The search window (margin) is NOT changed, so the number of search steps does. Slow for post-burn (margin 60 m) at 0.2 m: run
                 pre-burn and recovery first.
  coarse_trust   Does the coarse shift matter? Three variants: `apply_always` (confidence threshold 0:
                 the coarse shift is always propagated), `default` (threshold 0.5, as in the pipeline) and `apply_never` (threshold 1.01: the coarse shift is always discarded, the fine
                 stage starts from the original position). Compare the final transformation and the number of
                 correspondences between them.
  min_area_px    Minimum size of a mask component in pixels (default 30). Variants: --area-list
                 (default 1,10,30,100,300; 1 removes nothing). It is applied on BOTH grids (coarse and fine), so the
                 same number of pixels means a different ground area on each. Uses scripts/_run_pipeline_override.py,
                 which changes the default in memory: the pipeline code is not modified.

  n_tiles        Tiles per side of the ORB matching grid (default 5 x 5). Variants: --tiles-list
                 (default 3,4,5,6,8). Pre-burn and recovery only (post-burn uses the tiles just to group the patches).
  ransac_px      Tolerance of the per-tile RANSAC in fine pixels (default 4). Variants: --ransac-list
                 (default 2,3,4,6,8). Uses scripts/_run_pipeline_override.py. Pre-burn and recovery.
  tile_overlap   Overlap of the tiles in fine pixels (default 40). Variants: --overlap-list (default 0,20,40,80).
  orb_nfeatures  Maximum ORB keypoints per image and tile (default 6000). Variants: --orb-list (default 1500,3000,6000,12000).
  blob_k         Neighbours per patch in the geometric matching (default 8). --k-list (default 4,6,8,10,12). Post-burn.
  blob_solidity  Minimum solidity of a patch (campaign value 0.3). --solidity-list (default 0.1,0.3,0.5,0.7). Post-burn.
  blob_area      Patch area range in m2 as min:max (campaign 0.1:400). --blob-area-list
                 (default 0.05:400,0.1:400,0.5:400,1:400,0.1:100,0.1:1000). Post-burn.
  blob_tol       Distance tolerance of the geometric matching in m (campaign 1.5). --tol-list (default 0.75,1,1.5,2,3). Post-burn.
  blob_ecc       Maximum eccentricity of a patch (code default 0.9). --ecc-list (default 0.7,0.8,0.9,0.95). Post-burn.
  outlier_mad    Factor of the MAD rule of the global outlier rejection (default 5). --mad-list (default
                 2.5,3,5,7,10). Pre-burn and recovery (in post-burn the cap of 0.7 m decides, see outlier_cap).
  outlier_floor  Floor of that rejection threshold in metres (default 1.0). --floor-list (default 0.25,0.5,1,1.5,2). Pre-burn
                 and recovery.
  outlier_cap    Absolute cap of the rejection threshold in metres (post-burn campaign value 0.7). --cap-list (default
                 0.5,0.7,1,1.5,3). Post-burn. NOTE: with the floor at 1.0 m and a cap of 0.7 m, the threshold of the
                 post-burn runs is always exactly the cap, because min(max(1.0, MAD rule), 0.7) = 0.7.
  split_seed     Random seed of the train/validation split and of the RANSAC of the models (default 0).
                 --seed-list (default 0,1,2,3,4). All campaigns.
  val_fraction   Fraction of correspondences kept for validation (default 0.3). --vfrac-list (default 0.2,0.3,0.4).
  cpd_try        Non-rigid CPD refinement, which competes with the chosen global model. Variants: default
                 (alpha 2, beta 2 m) and alpha 0.5, alpha 5, beta 1, beta 4 m. Requires `pip install pycpd`. All campaigns.
                 Columns cpd_rmse and cpd_decision.
  qc_cell        Size of the real spatial cells of the QC (15 m, 30 m in post-burn). --qc-cell-list (default
                 10,15,20,30,45). It does not change the registration, only the cells in which its consistency is evaluated.
                 Columns cells, cell_std_dx and cell_std_dy.
  density        Registration repeated with a random fraction of the points of the cloud. --density-list (default
                 0.2,0.4,0.6,0.8,1.0; 1.0 uses the cloud as it is). Fixed seed 42 (subsample_las.py). All campaigns. Column las_points.
  blob_vs_orb    Same pipeline with ORB (`orb`) and with the surviving-vegetation patches of post-burn (`blob`), for pre-burn
                 and recovery.
  For the blob presets use --campaign postburn (they inherit the other post-burn options).

How to read the table (important)
  * The QC limits of the pipeline are expressed in PIXELS of the fine grid, so pass/fail and RMSE-in-pixels
    are NOT comparable between grid sizes. Compare in METRES.
  * The validation subset changes with the number of correspondences, so validation RMSE is not directly
    comparable between runs either.
  * Comparable quantities: number of correspondences (raw, after RANSAC, after rejection), independent
    cells with data, stability of the fitted dx, dy, rotation, and the independent residual offset
    `fus_off_m` of the fused cloud (0 = no residual offset detected at 0.1 m resolution).

Usage (cmd, one line)
  python scripts\\param_sweep.py --preset <name above> --tif "<ndvi.tif>" --las "<cloud.las>" --out-dir "<dir>"
  (--campaign recovery | postburn uses that campaign's options of scripts/run_combos.py; default preburn)
"""
import argparse
import csv
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_combos as rc  # noqa: E402  (parse_log, load_ref, fusion_diag)

NAN = float("nan")

# --fine-gsd 0.09 is explicit: the pipeline default is 0.08, and the presets coarse_gsd and min_area_px must run at the
# study value. The preset fine_gsd overrides it (its --fine-gsd comes later on the command line).
BASE_ARGS = ["--coarse-gsd", "0.4", "--fine-gsd", "0.09", "--n-tiles-x", "5", "--n-tiles-y", "5",
             "--max-tile-std-m", "0.2", "--detector", "orb",
             "--assume-las-crs", "EPSG:32630"]


PRESETS = ["fine_gsd", "coarse_gsd", "coarse_trust", "min_area_px", "n_tiles", "ransac_px", "tile_overlap",
           "orb_nfeatures", "blob_k", "blob_solidity", "blob_area", "blob_tol", "blob_ecc", "blob_vs_orb",
           "outlier_mad", "outlier_floor", "outlier_cap", "split_seed", "val_fraction", "cpd_try", "qc_cell", "density"]


def _num(pattern, txt, group=1, cast=float, last=False):
    ms = list(re.finditer(pattern, txt, re.M))
    if not ms:
        return NAN
    m = ms[-1] if last else ms[0]
    return cast(m.group(group))


def parse_extras(path):
    """Quantities of the log that run_combos.parse_log does not extract."""
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    d = {}
    m = re.search(r"Fine grid: (\d+)x(\d+) px", txt)
    d["grid_px"] = f"{m.group(1)}x{m.group(2)}" if m else ""
    d["las_points"] = _num(r"LAS loaded: ([\d,]+) points", txt.replace(",", "")) if re.search(r"LAS loaded", txt) else NAN
    d["ground_tif_pct"] = _num(r"% ground/path in TIF \(fine\): ([\d.]+)%", txt)
    m = re.search(r"% ground/path in LAS \(fine, '([^']+)'[^)]*\): ([\d.]+)%", txt)
    d["polarity"] = m.group(1) if m else ""
    d["ground_las_pct"] = float(m.group(2)) if m else NAN
    d["raw_corr"] = _num(r"Initial correspondences \(Lowe ratio\): (\d+)", txt, cast=int)
    d["ransac_inl"] = _num(r"Inliers after per-tile RANSAC: (\d+)", txt, cast=int)
    m = re.search(r"Correspondences: (\d+) total -> (\d+) training / (\d+) validation", txt)
    if m:
        d["kept"], d["n_train"], d["n_val"] = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        d["kept"] = d["n_train"] = d["n_val"] = NAN
    # second analysis (real spatial cells) is the one that counts for the QC
    m = list(re.finditer(r"Tiles with enough correspondences: (\d+) / (\d+)", txt))
    d["cells"] = f"{m[-1].group(1)}/{m[-1].group(2)}" if len(m) >= 2 else ""
    # shape filter of the cloud in the FINE stage: % of the mask kept if it fell back to the raw mask
    fine_txt = txt.split("STAGE B (fine resolution)", 1)[-1]
    kept = {}
    for mm in re.finditer(r"WARNING \(LAS '([^']+)', '[^']+' filter\): the shape filter left only "
                          r"([\d.]+)%", fine_txt):
        kept[mm.group(1)] = float(mm.group(2))
    d["las_filter"] = ("acts (>=15%)" if d["polarity"] not in kept
                       else f"reverted ({kept[d['polarity']]:.2f}% kept)")
    # surviving-vegetation patches (post-burn mode): candidates and inliers of the geometric matching
    d["blob_tif"] = _num(r"Candidate patches TIF: (\d+)", txt, cast=int)
    d["blob_las"] = _num(r"\| LAS: (\d+)", txt, cast=int)
    d["blob_inl"] = _num(r"Inliers found: (\d+) out of", txt, cast=int)
    # global outlier rejection: threshold used and fraction of the pool rejected
    d["rej_thr_m"] = _num(r"Rejection threshold: ([\d.]+) m", txt)
    m = re.search(r"Rejected: (\d+) / (\d+) \(([\d.]+)%\)", txt)
    d["rej_n"], d["rej_pool"], d["rej_pct"] = ((int(m.group(1)), int(m.group(2)), float(m.group(3))) if m
                                                else (NAN, NAN, NAN))
    # CPD competition (only with --try-cpd)
    m = re.search(r"Evaluated on the SAME validation set as the model '[^']+': RMSE=([\d.]+) m \(rigid/affine: ([\d.]+) m\)", txt)
    d["cpd_rmse"] = float(m.group(1)) if m else NAN
    d["cpd_decision"] = ("replaces" if "CPD REPLACES" in txt else "does not replace" if "CPD does NOT replace" in txt
                         else "")
    # ICP cross-check: sensitivity to the matching radius "radius:n/extra_dx/extra_dy", entries separated by " | "
    sens = [f"{m_.group(1)}:{m_.group(2)}/{m_.group(4)}/{m_.group(5)}" for m_ in re.finditer(
        r"^\s+(\d+\.\d+)\s+(\d+)\s+([\d.]+)\s+([-+]?[\d.]+)\s+([-+]?[\d.]+)\s*$", txt.split(
            "Sensitivity analysis to the matching radius", 1)[-1] if "Sensitivity analysis" in txt else "", re.M)]
    d["icp_sens"] = " | ".join(sens)
    d["icp_local_min"] = "possible local minimum" in txt
    # real-cell spatial consistency (the LAST "Per-tile shift" report of the log): std of the cell shifts
    sm = list(re.finditer(r"Per-tile shift . std: dx=([\d.]+) m, dy=([\d.]+) m", txt))
    d["cell_std_dx"] = float(sm[-1].group(1)) if len(sm) >= 2 else NAN
    d["cell_std_dy"] = float(sm[-1].group(2)) if len(sm) >= 2 else NAN
    d["kp_tif"] = _num(r"Keypoints TIF: (\d+)", txt, cast=int)
    d["kp_las"] = _num(r"Keypoints LAS: (\d+)", txt, cast=int)
    d["coarse_discarded"] = bool(re.search(r"discarded and Stage D/E starts", txt))
    m = re.search(r"Final coarse shift: dx=([-+\d.]+) m, dy=([-+\d.]+) m \(confidence=([\d.]+), method=([^)]*)\)", txt)
    d["coarse_conf"] = float(m.group(3)) if m else NAN
    d["coarse_method"] = m.group(4) if m else ""
    # Coarse stage in detail: phase estimate of each polarity and, if it was run,
    # the exhaustive-search reinforcement. Format "polarity:dx/dy/confidence", entries separated by " | ".
    ph = [f"{m_.group(1)}:{m_.group(2)}/{m_.group(3)}/{m_.group(4)}" for m_ in re.finditer(
        r"% ground/path in LAS \(([^,)]+), coarse\): [\d.]+%\s*\n\s*-> dx=([-+\d.]+) m, dy=([-+\d.]+) m, "
        r"confidence=([\d.]+) \(phase\)", txt)]
    d["coarse_phase"] = " | ".join(ph)
    ex = [f"{m_.group(1)}:{m_.group(2)}/{m_.group(3)}/{m_.group(4)}" for m_ in re.finditer(
        r"Exhaustive search \('([^']+)'\): dx=([-+\d.]+) m, dy=([-+\d.]+) m \(score=([\d.]+)\)", txt)]
    d["coarse_exhaustive"] = " | ".join(ex) if ex else "not run"
    # FINAL polarity: the first choice ("Chosen hypothesis") can be replaced after the exhaustive search
    # ("Hypothesis changed from 'a' to 'b' after the exhaustive search").
    pol = ""
    for m_ in re.finditer(r"Chosen hypothesis: '([^']+)'|Hypothesis changed from '[^']+' to '([^']+)'", txt):
        pol = m_.group(1) or m_.group(2)
    d["coarse_pol"] = pol
    return d


def build_variants(args):
    """List of (name, extra pipeline arguments, extra environment variables)."""
    if args.preset == "fine_gsd":
        return [(f"gsd{g}", ["--fine-gsd", g], {}) for g in args.gsd_list.split(",")]
    if args.preset == "coarse_gsd":
        # BASE_ARGS carries --coarse-gsd 0.4; the later occurrence wins in argparse.
        return [(f"coarse{g}", ["--coarse-gsd", g], {}) for g in args.coarse_list.split(",")]
    if args.preset == "coarse_trust":
        return [("apply_always", ["--coarse-min-confidence", "0.0"], {}),
                ("default", [], {}),
                ("apply_never", ["--coarse-min-confidence", "1.01"], {})]
    if args.preset == "min_area_px":
        return [(f"area{n}", [], {"SWEEP_MIN_AREA_PX": n}) for n in args.area_list.split(",")]
    if args.preset == "n_tiles":
        return [(f"tiles{n}x{n}", ["--n-tiles-x", n, "--n-tiles-y", n], {}) for n in args.tiles_list.split(",")]
    if args.preset == "ransac_px":
        return [(f"ransac{n}px", [], {"SWEEP_RANSAC_PX": n}) for n in args.ransac_list.split(",")]
    if args.preset == "tile_overlap":
        return [(f"overlap{n}px", [], {"SWEEP_TILE_OVERLAP_PX": n}) for n in args.overlap_list.split(",")]
    if args.preset == "orb_nfeatures":
        return [(f"orb{n}", [], {"SWEEP_ORB_NFEATURES": n}) for n in args.orb_list.split(",")]
    if args.preset == "blob_k":
        return [(f"k{n}", ["--blob-k-neighbors", n], {}) for n in args.k_list.split(",")]
    if args.preset == "blob_solidity":
        return [(f"solidity{n}", ["--blob-min-solidity", n], {}) for n in args.solidity_list.split(",")]
    if args.preset == "blob_area":
        out = []
        for pair in args.blob_area_list.split(","):
            lo, hi = pair.split(":")
            out.append((f"area{lo}-{hi}", ["--blob-min-area-m2", lo, "--blob-max-area-m2", hi], {}))
        return out
    if args.preset == "blob_tol":
        return [(f"tol{n}", ["--blob-distance-tolerance-m", n], {}) for n in args.tol_list.split(",")]
    if args.preset == "blob_ecc":
        return [(f"ecc{n}", ["--blob-max-eccentricity", n], {}) for n in args.ecc_list.split(",")]
    if args.preset == "outlier_mad":
        return [(f"mad{n}", ["--outlier-mad-thresh", n], {}) for n in args.mad_list.split(",")]
    if args.preset == "outlier_floor":
        return [(f"floor{n}", ["--outlier-min-abs-m", n], {}) for n in args.floor_list.split(",")]
    if args.preset == "outlier_cap":
        return [(f"cap{n}", ["--outlier-max-abs-m", n], {}) for n in args.cap_list.split(",")]
    if args.preset == "split_seed":
        return [(f"seed{n}", [], {"SWEEP_SEED": n}) for n in args.seed_list.split(",")]
    if args.preset == "val_fraction":
        return [(f"val{n}", [], {"SWEEP_VAL_FRACTION": n}) for n in args.vfrac_list.split(",")]
    if args.preset == "cpd_try":
        return [("cpd_default", ["--try-cpd"], {}),
                ("cpd_alpha0.5", ["--try-cpd", "--cpd-alpha", "0.5"], {}),
                ("cpd_alpha5", ["--try-cpd", "--cpd-alpha", "5"], {}),
                ("cpd_beta1", ["--try-cpd", "--cpd-beta", "1"], {}),
                ("cpd_beta4", ["--try-cpd", "--cpd-beta", "4"], {})]
    if args.preset == "qc_cell":
        return [(f"cell{n}m", ["--spatial-consistency-cell", n], {}) for n in args.qc_cell_list.split(",")]
    if args.preset == "density":
        return [(f"d{round(float(n) * 100):d}pct", [], {"SWEEP_DENSITY": n}) for n in args.density_list.split(",")]
    if args.preset == "blob_vs_orb":
        return [("orb", [], {}),
                ("blob", ["--use-blob-correspondences", "--blob-min-area-m2", "0.1", "--blob-min-solidity", "0.3",
                          "--blob-distance-tolerance-m", "1.5"], {})]
    raise ValueError(args.preset)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", required=True, choices=PRESETS)
    ap.add_argument("--tif", required=True)
    ap.add_argument("--las", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--project-dir", default=os.path.dirname(HERE),
                    help="Folder of the repository (where `python -m tif_las_registration.pipeline` runs).")
    ap.add_argument("--campaign", default="preburn", choices=["preburn", "recovery", "postburn"],
                    help="Campaign options as in scripts/run_combos.py (search margin, and for post-burn the "
                         "surviving-vegetation patches options). Default: preburn.")
    ap.add_argument("--coarse-search-margin", default=None,
                    help="Overrides the search margin of the campaign (metres).")
    ap.add_argument("--gsd-list", default="0.05,0.07,0.09,0.12", help="Preset fine_gsd (m/pixel).")
    ap.add_argument("--coarse-list", default="0.2,0.4,0.8", help="Preset coarse_gsd (m/pixel).")
    ap.add_argument("--area-list", default="1,10,30,100,300", help="Preset min_area_px (pixels).")
    ap.add_argument("--tiles-list", default="3,4,5,6,8", help="Preset n_tiles (tiles per side).")
    ap.add_argument("--ransac-list", default="2,3,4,6,8", help="Preset ransac_px (fine pixels).")
    ap.add_argument("--overlap-list", default="0,20,40,80", help="Preset tile_overlap (fine pixels).")
    ap.add_argument("--orb-list", default="1500,3000,6000,12000", help="Preset orb_nfeatures.")
    ap.add_argument("--k-list", default="4,6,8,10,12", help="Preset blob_k.")
    ap.add_argument("--solidity-list", default="0.1,0.3,0.5,0.7", help="Preset blob_solidity.")
    ap.add_argument("--blob-area-list", default="0.05:400,0.1:400,0.5:400,1:400,0.1:100,0.1:1000",
                    help="Preset blob_area, as min:max in m2.")
    ap.add_argument("--tol-list", default="0.75,1,1.5,2,3", help="Preset blob_tol (m).")
    ap.add_argument("--ecc-list", default="0.7,0.8,0.9,0.95", help="Preset blob_ecc.")
    ap.add_argument("--mad-list", default="2.5,3,5,7,10", help="Preset outlier_mad.")
    ap.add_argument("--floor-list", default="0.25,0.5,1,1.5,2", help="Preset outlier_floor (m).")
    ap.add_argument("--cap-list", default="0.5,0.7,1,1.5,3", help="Preset outlier_cap (m).")
    ap.add_argument("--seed-list", default="0,1,2,3,4", help="Preset split_seed.")
    ap.add_argument("--vfrac-list", default="0.2,0.3,0.4", help="Preset val_fraction.")
    ap.add_argument("--density-list", default="0.2,0.4,0.6,0.8,1.0", help="Preset density (fractions of the points).")
    ap.add_argument("--qc-cell-list", default="10,15,20,30,45", help="Preset qc_cell (m).")
    ap.add_argument("--keep-las", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", help="Reuse logs that already finished.")
    a = ap.parse_args(argv)

    os.makedirs(a.out_dir, exist_ok=True)
    ref, tr = rc.load_ref(a.tif)
    campaign_args = list(rc.CAMPAIGNS[a.campaign])
    if a.coarse_search_margin is not None and "--coarse-search-margin" in campaign_args:
        campaign_args[campaign_args.index("--coarse-search-margin") + 1] = str(a.coarse_search_margin)
    rows = []
    for name, extra, extra_env in build_variants(a):
        d_out = os.path.join(a.out_dir, a.preset, name)
        os.makedirs(d_out, exist_ok=True)
        log = os.path.join(d_out, "log.txt")
        las_out = os.path.join(d_out, "fusion.las")
        finished = os.path.isfile(log) and re.search(
            r"reliable\?:\s+(YES|NO)", open(log, "r", encoding="utf-8", errors="replace").read())
        t0 = time.time()
        if a.skip_existing and finished:
            print(f"[{name}] reusing existing log", flush=True)
        else:
            entry = ["-m", "tif_las_registration.pipeline"]
            env_extra = {k: v for k, v in extra_env.items() if k != "SWEEP_DENSITY"}
            if env_extra:   # presets that change a default in memory (see _run_pipeline_override.py)
                entry = [os.path.join(HERE, "_run_pipeline_override.py")]
            las_in, las_tmp = a.las, None
            if "SWEEP_DENSITY" in extra_env and float(extra_env["SWEEP_DENSITY"]) < 1.0:
                import subsample_las
                las_tmp = las_in = os.path.join(d_out, "subsample.las")
                subsample_las.subsample(a.las, las_tmp, float(extra_env["SWEEP_DENSITY"]))
            cmd = [sys.executable, "-u"] + entry + [
                   "--tif", a.tif, "--las", las_in, "--out", las_out,
                   ] + campaign_args + BASE_ARGS + extra
            print(f"[{name}] running: {' '.join(extra) or ' '.join(f'{k}={v}' for k, v in extra_env.items())}",
                  flush=True)
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", **env_extra)
            with open(log, "w", encoding="utf-8") as fh:
                subprocess.run(cmd, cwd=a.project_dir, env=env, stdout=fh, stderr=subprocess.STDOUT)
            if las_tmp and os.path.isfile(las_tmp):
                os.remove(las_tmp)
        d = rc.parse_log(log)
        d.update(parse_extras(log))
        if a.preset == "density" and math.isnan(d.get("las_points", NAN)):
            # the log only prints 'LAS loaded' when the fusion runs (QC passed): take it from the nominal fraction
            import laspy
            d["las_points"] = float(round(laspy.open(a.las).header.point_count * float(extra_env["SWEEP_DENSITY"])))
        d["name"] = name
        d["options"] = " ".join(extra) or " ".join(f"{k}={v}" for k, v in extra_env.items())
        d["minutes"] = round((time.time() - t0) / 60, 1)
        diag = dict(fus_r0=NAN, fus_rbest=NAN, fus_ox=NAN, fus_oy=NAN, fus_off_m=NAN, fus_gain=NAN)
        if os.path.isfile(las_out):
            try:
                diag.update(rc.fusion_diag(las_out, ref, tr))
            except Exception as e:  # noqa
                print(f"[{name}] independent offset sweep failed: {e}")
            if not a.keep_las:
                os.remove(las_out)
        d.update(diag)
        rows.append(d)

    cols = ["name", "status", "options", "las_points", "grid_px", "ground_tif_pct", "ground_las_pct", "las_filter",
            "coarse_discarded", "coarse_phase", "coarse_exhaustive", "coarse_pol", "coarse_conf", "coarse_method", "coarse_dx", "coarse_dy", "blob_tif", "blob_las", "blob_inl", "rej_thr_m", "rej_n", "rej_pool", "rej_pct", "kp_tif", "kp_las", "raw_corr", "ransac_inl", "kept", "n_val", "cells", "cell_std_dx", "cell_std_dy", "model", "fine_dx", "fine_dy", "rot_deg",
            "rmse", "p95", "inl", "inl_tot", "icp_extra", "icp_sens", "icp_local_min", "cpd_rmse", "cpd_decision", "qc", "fus_r0", "fus_rbest", "fus_ox", "fus_oy",
            "fus_off_m", "minutes"]
    csv_path = os.path.join(a.out_dir, f"sweep_{a.preset}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])
    print("\n" + " | ".join(cols))
    for r in rows:
        print(" | ".join(str(round(r[c], 3)) if isinstance(r.get(c), float) and not math.isnan(r[c])
                          else str(r.get(c, "")) for c in cols))
    print(f"\nTable written to: {csv_path}")
    print("Compare in METRES (QC limits and validation sets change with the grid size); see the docstring.")


if __name__ == "__main__":
    main()
