#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
INDEPENDENT check of the shift of a LAS cloud with respect to a TIF.
It does not use the pipeline. It virtually moves the cloud over a grid of shifts
(+-radius m) and, for each one, correlates the NDVI of the TIF with the cloud's
own RGB greenness (G/(R+G+B)). The shift with the highest correlation is
the one that best aligns the two datasets.

Convention: the shift that has to be ADDED to the cloud coordinates is printed
(the same sign as the pipeline's 'Initial (coarse) shift').

Usage:
  python check_offset.py --las "<cloud.las>" --tif "<ndvi.tif>" --radius 40 ^
      --test=-1.6,21.2 --test=-0.1,1.9
(write --test=dx,dy with the sign attached; it can be repeated: it compares the correlation at those specific shifts)
"""
import argparse
import math
import numpy as np
import run_combos as rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--las", required=True)
    ap.add_argument("--tif", required=True)
    ap.add_argument("--radius", type=float, default=40.0)
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=80000, help="number of cloud points to use")
    ap.add_argument("--test", action="append", default=[], help="dx,dy to evaluate (repeatable)")
    a = ap.parse_args()

    ref, tr = rc.load_ref(a.tif)
    x, y, gr = rc.las_sample(a.las, a.n)
    offs = np.arange(-a.radius, a.radius + 1e-9, a.step)
    grid = np.full((len(offs), len(offs)), np.nan)   # [iy, ix]
    print(f"Sweep of {len(offs)**2} shifts (step {a.step} m, +-{a.radius} m) ...", flush=True)
    for i, oy in enumerate(offs):
        for j, ox in enumerate(offs):
            grid[i, j] = rc.pearson(rc.sample_raster(ref, tr, x, y, ox, oy), gr)
    r00 = rc.pearson(rc.sample_raster(ref, tr, x, y), gr)

    # best local maxima separated by >= 3 steps
    order = np.argsort(np.nan_to_num(grid, nan=-9).ravel())[::-1]
    peaks = []
    for k in order:
        i, j = divmod(int(k), len(offs))
        if all(max(abs(i - pi), abs(j - pj)) >= 3 for pi, pj, _ in peaks):
            peaks.append((i, j, grid[i, j]))
        if len(peaks) >= 5:
            break
    print(f"\nCorrelation without moving the cloud (0,0): {r00:.3f}")
    print("Best shifts of the sweep (dx, dy) -> r:")
    for n, (i, j, r) in enumerate(peaks):
        print(f"  {n+1}. ({offs[j]:+.1f}, {offs[i]:+.1f}) m -> {r:.3f}")

    # refinement around the best one
    bi, bj, _ = peaks[0]
    fine = np.arange(-a.step, a.step + 1e-9, 0.1)
    best = (-9, 0, 0)
    for fy in fine:
        for fx in fine:
            ox, oy = offs[bj] + fx, offs[bi] + fy
            r = rc.pearson(rc.sample_raster(ref, tr, x, y, ox, oy), gr)
            if not math.isnan(r) and r > best[0]:
                best = (r, ox, oy)
    print(f"\nRefined maximum: ({best[1]:+.2f}, {best[2]:+.2f}) m -> r = {best[0]:.3f}")

    if a.test:
        print("\nShifts to check:")
        for t in a.test:
            tx, ty = (float(v) for v in t.split(","))
            r = rc.pearson(rc.sample_raster(ref, tr, x, y, tx, ty), gr)
            print(f"  ({tx:+.2f}, {ty:+.2f}) m -> r = {r:.3f}   (distance to the maximum: "
                  f"{math.hypot(tx-best[1], ty-best[2]):.1f} m)")
    # contrast: mean correlation of the sweep, to know whether the peak stands out
    v = grid[np.isfinite(grid)]
    print(f"\nContrast: mean r of the sweep = {v.mean():.3f}, maximum = {v.max():.3f}, "
          f"minimum = {v.min():.3f}")


if __name__ == "__main__":
    main()
