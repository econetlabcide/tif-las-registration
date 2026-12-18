"""
Stages 11 and 12 — Spatial consistency between regions / deformation
diagnosis.

For each tile with enough inliers, an approximate LOCAL shift is
computed (median of the tile-by-tile residuals with respect to a pure
translation) and the dispersion of those shifts across the whole plot is
analysed:

- If all the tiles agree on roughly the same shift (low dispersion) ->
  there is evidence that a GLOBAL model (translation/rigid/affine) is
  appropriate.
- If the shift varies substantially from one area to another -> there is
  evidence of local deformation, and a single global model will NOT
  capture it well. In that case the pipeline must warn explicitly, not
  silently force a global fit.

This is purely diagnostic: it does not yet decide which model to use
(that is done by model_fitting.select_best_model), but it conditions
whether it makes sense to evaluate a non-rigid model later, and it feeds
the quality-control report.
"""
from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class RegionalConsistencyResult:
    n_tiles_with_data: int
    n_tiles_total: int
    per_tile_dx: np.ndarray
    per_tile_dy: np.ndarray
    per_tile_n_inliers: np.ndarray
    per_tile_row: np.ndarray
    per_tile_col: np.ndarray
    std_dx_m: float
    std_dy_m: float
    range_dx_m: float
    range_dy_m: float
    max_pairwise_diff_m: float
    coverage_ok: bool
    consistency_ok: bool

    def print_report(self, coverage_min_tiles: int, consistency_max_std_m: float) -> None:
        print("=== STAGE E: SPATIAL CONSISTENCY BY REGION ===")
        print(f"Tiles with enough correspondences: "
              f"{self.n_tiles_with_data} / {self.n_tiles_total}")
        print(f"Per-tile shift — std: dx={self.std_dx_m:.4f} m, "
              f"dy={self.std_dy_m:.4f} m")
        print(f"Per-tile shift — range: dx={self.range_dx_m:.4f} m, "
              f"dy={self.range_dy_m:.4f} m")
        print(f"Maximum difference between pairs of tiles: {self.max_pairwise_diff_m:.4f} m")
        print(f"Sufficient spatial coverage (>= {coverage_min_tiles} tiles): "
              f"{'YES' if self.coverage_ok else 'NO'}")
        print(f"Consistency between tiles (std <= {consistency_max_std_m} m): "
              f"{'YES' if self.consistency_ok else 'NO -> possible local deformation'}")
        print()


def analyze(tile_results, min_inliers_per_tile: int = 6,
            coverage_min_tiles: int = 4, consistency_max_std_m: float = 0.05) -> RegionalConsistencyResult:
    dxs, dys, ns, rows, cols = [], [], [], [], []
    for t in tile_results:
        if t.n_inliers < min_inliers_per_tile:
            continue
        xy_tif_in = t.xy_tif[t.inlier_mask]
        xy_las_in = t.xy_las_raw[t.inlier_mask]
        diffs = xy_tif_in - xy_las_in
        med = np.median(diffs, axis=0)
        dxs.append(med[0])
        dys.append(med[1])
        ns.append(t.n_inliers)
        rows.append(t.tile_row)
        cols.append(t.tile_col)

    n_total = len({(t.tile_row, t.tile_col) for t in tile_results})

    if len(dxs) < 2:
        return RegionalConsistencyResult(
            n_tiles_with_data=len(dxs), n_tiles_total=n_total,
            per_tile_dx=np.array(dxs), per_tile_dy=np.array(dys),
            per_tile_n_inliers=np.array(ns), per_tile_row=np.array(rows),
            per_tile_col=np.array(cols),
            std_dx_m=float("nan"), std_dy_m=float("nan"),
            range_dx_m=float("nan"), range_dy_m=float("nan"),
            max_pairwise_diff_m=float("nan"),
            coverage_ok=False, consistency_ok=False)

    dxs_a = np.array(dxs)
    dys_a = np.array(dys)
    pts = np.stack([dxs_a, dys_a], axis=1)
    pairwise = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    max_pairwise = float(pairwise.max())

    coverage_ok = len(dxs) >= coverage_min_tiles
    consistency_ok = (float(dxs_a.std()) <= consistency_max_std_m and
                       float(dys_a.std()) <= consistency_max_std_m)

    return RegionalConsistencyResult(
        n_tiles_with_data=len(dxs), n_tiles_total=n_total,
        per_tile_dx=dxs_a, per_tile_dy=dys_a,
        per_tile_n_inliers=np.array(ns), per_tile_row=np.array(rows),
        per_tile_col=np.array(cols),
        std_dx_m=float(dxs_a.std()), std_dy_m=float(dys_a.std()),
        range_dx_m=float(dxs_a.max() - dxs_a.min()),
        range_dy_m=float(dys_a.max() - dys_a.min()),
        max_pairwise_diff_m=max_pairwise,
        coverage_ok=coverage_ok, consistency_ok=consistency_ok,
    )


def analyze_spatial(xy_tif: np.ndarray, xy_las_raw: np.ndarray, cell_size_m: float,
                     min_points_per_cell: int = 6, coverage_min_cells: int = 4,
                     consistency_max_std_m: float = 0.05,
                     model=None) -> RegionalConsistencyResult:
    """Same as `analyze()`, but grouping by REAL SPATIAL CELL (in world
    coordinates) instead of by crop-tile index.

    Why this is necessary: the tiles in `feature_matching.py` are cropped
    with overlap (`tile_overlap_px`) so as not to lose features at the
    edges. That means a single real cluster of points (e.g. a heavily
    textured path junction) can fall inside the overlap zone of 2-3
    neighbouring tiles, and each one detects it and counts it as if it
    were an independent "tile with data" — exactly this was seen in a real
    run: 3 tiles "with enough data", with the same dx identical down to
    the last decimal in all three, which shows they were not independent
    spatial evidence, but the same cluster counted several times.

    This function groups ALL the pooled correspondences (already
    de-duplicated of tile overlap, because they are grouped by real
    position, not by which tile found them) into its own grid of cell
    size `cell_size_m`, and requires the cells with enough points
    (`coverage_min_cells`) to have centres genuinely separated from one
    another (at least `cell_size_m` apart, by construction of the grid
    itself) before considering that there is genuine spatial coverage.

    `model` (optional, any object with `.apply(xy)`): when given, the per-cell
    shift is that of the RESIDUAL left after applying the fitted model,
    `xy_tif - model.apply(xy_las_raw)`, instead of the raw shift
    `xy_tif - xy_las_raw`. The raw shift varies across the plot whenever the
    true misalignment includes a small rotation or scale (it is exactly what a
    similarity/affine model corrects), and that spread grows with the size of
    the plot. The residual spread only reports what the global model does NOT
    explain, which is what the question "is there local deformation that a
    single global model cannot capture?" really asks.
    """
    if len(xy_tif) == 0:
        return RegionalConsistencyResult(
            n_tiles_with_data=0, n_tiles_total=0,
            per_tile_dx=np.array([]), per_tile_dy=np.array([]),
            per_tile_n_inliers=np.array([]), per_tile_row=np.array([]),
            per_tile_col=np.array([]),
            std_dx_m=float("nan"), std_dy_m=float("nan"),
            range_dx_m=float("nan"), range_dy_m=float("nan"),
            max_pairwise_diff_m=float("nan"), coverage_ok=False, consistency_ok=False)

    cell_row = np.floor(xy_tif[:, 1] / cell_size_m).astype(np.int64)
    cell_col = np.floor(xy_tif[:, 0] / cell_size_m).astype(np.int64)
    cell_ids = cell_row * 1_000_000 + cell_col  # unique key per cell

    if model is not None:
        diffs_all = xy_tif - model.apply(xy_las_raw)
    else:
        diffs_all = xy_tif - xy_las_raw

    dxs, dys, ns, rows, cols = [], [], [], [], []
    for cid in np.unique(cell_ids):
        mask = cell_ids == cid
        if mask.sum() < min_points_per_cell:
            continue
        med = np.median(diffs_all[mask], axis=0)
        dxs.append(med[0])
        dys.append(med[1])
        ns.append(int(mask.sum()))
        rows.append(int(cid // 1_000_000))
        cols.append(int(cid % 1_000_000))

    n_total = len(np.unique(cell_ids))

    if len(dxs) < 2:
        return RegionalConsistencyResult(
            n_tiles_with_data=len(dxs), n_tiles_total=n_total,
            per_tile_dx=np.array(dxs), per_tile_dy=np.array(dys),
            per_tile_n_inliers=np.array(ns), per_tile_row=np.array(rows),
            per_tile_col=np.array(cols),
            std_dx_m=float("nan"), std_dy_m=float("nan"),
            range_dx_m=float("nan"), range_dy_m=float("nan"),
            max_pairwise_diff_m=float("nan"),
            coverage_ok=False, consistency_ok=False)

    dxs_a = np.array(dxs)
    dys_a = np.array(dys)
    pts = np.stack([dxs_a, dys_a], axis=1)
    pairwise = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    max_pairwise = float(pairwise.max())

    coverage_ok = len(dxs) >= coverage_min_cells
    consistency_ok = (float(dxs_a.std()) <= consistency_max_std_m and
                       float(dys_a.std()) <= consistency_max_std_m)

    return RegionalConsistencyResult(
        n_tiles_with_data=len(dxs), n_tiles_total=n_total,
        per_tile_dx=dxs_a, per_tile_dy=dys_a,
        per_tile_n_inliers=np.array(ns), per_tile_row=np.array(rows),
        per_tile_col=np.array(cols),
        std_dx_m=float(dxs_a.std()), std_dy_m=float(dys_a.std()),
        range_dx_m=float(dxs_a.max() - dxs_a.min()),
        range_dy_m=float(dys_a.max() - dys_a.min()),
        max_pairwise_diff_m=max_pairwise,
        coverage_ok=coverage_ok, consistency_ok=consistency_ok,
    )
