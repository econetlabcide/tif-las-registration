# tif-las-registration

2D geometric registration of a **drone NDVI orthomosaic (GeoTIFF)** with a **LAS point cloud** (LiDAR or photogrammetric), followed by **fusion of the NDVI (and, optionally, five multispectral bands) onto every point** of the cloud.

Developed for a **controlled-burn study in Buñol (Valencia, Spain)** with three campaigns (pre-burn, post-burn and recovery), but the pipeline is generic and works for any TIF + LAS pair.

**Archived version used in the manuscript:** <https://doi.org/10.5281/zenodo.25484726> (code) · input data: <https://doi.org/10.5281/zenodo.25378884>.

> **Status:** functional pipeline, validated on real data by its authors. This repository adds an automated test suite and synthetic-data checks (see section 12). There are two open findings worth reading before publishing results: H1 and H2 (see section 13).

---

## 1. Overview

For a given campaign, the pipeline:

1. checks that the TIF and the LAS are comparable (CRS, units, overlap);
2. estimates a coarse shift and then a fine transformation model (translation, rigid, similarity or affine) from **shape correspondences** between the two sources — never by comparing NDVI values;
3. validates the model on points that were not used to fit it and issues a **quality-control report** (reliable / not reliable);
4. if it is reliable, **shifts the cloud's X,Y** (Z is untouched) and **samples the raster NDVI** at the corrected position, writing a new LAS with the NDVI and a per-point quality flag.

## 2. Objectives and scope

- Achieve the **highest possible relative spatial correspondence** between TIF and LAS before transferring spectral information to the cloud.
- Make every decision **auditable**: the pipeline prints what it does and why, produces control figures, and stores the applied model in the LAS itself (`FUSION_RASTER` VLR).
- **Out of scope:** 3D registration (X,Y only), correcting the **absolute** georeferencing accuracy (there are no GNSS/RTK control points, so the report's figures are *relative* accuracy), and registering several epochs to each other (each campaign is processed separately).

## 3. The problem it solves

An NDVI orthomosaic and a LAS point cloud of the same plot are often offset by several metres (sometimes with a small rotation or scale difference as well). Assigning NDVI point by point without correcting this puts spectral values in the wrong place. Registering "NDVI against NDVI" would be circular, so this pipeline registers **shapes** (track/ground masks, or surviving-vegetation patches after a burn) derived independently from each source.

## 4. Main features

| Feature | Where |
|---|---|
| CRS validation with `pyproj` (semantic equivalence and practical offset between CRSs) | `crs_validation.py` |
| 2D structural representations (masks, distance field, skeleton) of the TIF and the LAS | `tif_representations.py`, `las_representations.py`, `shape_filters.py` |
| Coarse registration by phase correlation (plus an exhaustive-search fallback) | `coarse_registration.py` |
| Fine matching by tiles (AKAZE/ORB + RANSAC) | `feature_matching.py` |
| Matching by **surviving-vegetation patches** (geometric pattern, astrometry-style) for post-burn scenes | `blob_matching.py` |
| Outlier rejection, fitting of four models, train/validation split and selection of the simplest model within a tolerance | `model_fitting.py` |
| Spatial consistency between regions | `regional_consistency.py` |
| Independent 2D ICP check plus radius-sensitivity analysis | `icp2d.py` |
| Optional non-rigid refinement (CPD) | `cpd_registration.py` |
| Quality report and GO/NO-GO decision | `qc_report.py` |
| Fusion: applies the model, samples NDVI, writes the LAS | `apply_fusion.py` |
| Multispectral bands (`ms_blue/green/red/rededge/nir`) inheriting the NDVI registration | `band_fusion.py` |
| 20+ control figures | `visualization.py` |
| Analysis scripts for the paper | `scripts/` |

## 5. Architecture and technologies

Python ≥ 3.10 (tested on 3.11, 3.12 and 3.13) · `numpy`, `scipy`, `scikit-image`, `opencv` (AKAZE/ORB, affine), `rasterio`, `laspy` 2.x, `pyproj`, `matplotlib`. Optional: `pycpd` (CPD), `torch` + `kornia` (LoFTR diagnostic scripts only).

```mermaid
%%{init: {'themeVariables': {'fontSize': '22px'}, 'flowchart': {'nodeSpacing': 18, 'rankSpacing': 28, 'padding': 6, 'htmlLabels': true}}}%%
flowchart TB
    subgraph R1["Correspondences"]
        direction LR
        IN["NDVI TIF<br/>+ LAS"] --> AB["Stages A-B<br/>crs_validation,<br/>coarse grids"]
        AB --> C["Stage C<br/>coarse registration<br/>(phase correlation,<br/>2 polarities)<br/>+ Stage B fine"]
        C --> D{"--use-blob-<br/>correspondences?"}
        D -- no --> DE1["Stage D/E<br/>feature_matching<br/>AKAZE/ORB per tile"]
        D -- yes --> DE2["Stage D/E<br/>blob_matching<br/>geometric pattern"]
        DE1 --> OUT["Outlier rejection<br/>+ spatial<br/>consistency"]
        DE2 --> OUT
    end
    subgraph R2["Model selection and quality control"]
        direction LR
        M["model_fitting<br/>translation · rigid ·<br/>similarity · affine<br/>(train/val split,<br/>simplest model)"] --> CPD["cpd_registration<br/>(optional)"]
        CPD --> ICP["icp2d<br/>cross-check +<br/>sensitivity"]
        M --> ICP
        ICP --> QC{"qc_report<br/>reliable?"}
        QC -- no --> STOP["Aborts (exit code 2)<br/>unless --force /<br/>--skip-correction"]
        V["visualization<br/>(figures at<br/>each stage)"] -.-> QC
    end
    subgraph R3["Fusion"]
        direction LR
        F["apply_fusion<br/>corrected X,Y +<br/>NDVI + QA flag"] --> MS["band_fusion<br/>(optional)<br/>ms_* bands"]
        F --> LASOUT["Fused LAS"]
        MS --> LASOUT
    end
    R1 --> R2
    R2 -- "qc_report: yes" --> R3
```

Campaign analysis workflow with the helper scripts:

```mermaid
flowchart LR
    B["5 band TIFs"] --> MBC["make_band_combos.py<br/>indices and combinations"]
    MBC --> RC["run_combos.py<br/>pipeline per combination<br/>+ fusion diagnostic"]
    RC --> CSV["resumen_<campaign>.csv"]
    P["pipeline --export-all-models"] --> DA["discussion_analysis.py<br/>models · temporal · height"]
    SUB["subsample_las.py<br/>20/40/60/80 %"] --> P
    CO["check_offset.py"] -. independent check .-> P
```

## 6. Folder structure

```
tif-las-registration/
├── tif_las_registration/        # the package (the pipeline)
│   ├── pipeline.py              #   orchestrator + CLI  (python -m tif_las_registration.pipeline)
│   ├── crs_validation.py  grid_utils.py  tif_representations.py  las_representations.py
│   ├── shape_filters.py  coarse_registration.py  feature_matching.py  blob_matching.py
│   ├── regional_consistency.py  model_fitting.py  icp2d.py  cpd_registration.py
│   ├── qc_report.py  apply_fusion.py  band_fusion.py  visualization.py
├── scripts/                     # campaign and analysis utilities (not part of the pipeline)
│   ├── make_band_combos.py  run_combos.py  check_offset.py  subsample_las.py
│   ├── param_sweep.py  _run_pipeline_override.py  tau_from_logs.py  layer_sensitivity.py
│   ├── figure_correspondences.py  figure_models.py  figure_model_differences.py  figure_cpd_extent.py
│   ├── figure_layer_summary.py  figure_layer_ndvi.py  figure_offset_surface.py  figure_vertical.py  plot_crop_comparison.py
│   ├── figure_qc_cells.py  figure_displacement_map.py  figure_displacement_zoom.py  index_sensitivity.py  loftr_figure_3panel.py
│   ├── discussion_analysis.py  histograma.py
│   └── blob_diagnostic.py  loftr_diagnostic.py  analizar_correspondencias_loftr.py  loftr_figure.py
├── tests/                       # pytest + synthetic data generator
├── .github/workflows/ci.yml
├── pyproject.toml  requirements*.txt
```

## 7. Prerequisites

- Python 3.10 or later (tested on 3.11, 3.12 and 3.13; 3.10 untested).
- For real data, **enough RAM** to load the whole LAS (fusion uses `laspy.read()`; with ~100 M points budget several GB) and disk space for the output LAS files.
- The LAS must carry **RGB** (the LAS signal used for registration is greenness `G/(R+G+B)` or "warmth" `R−B`). Without RGB the pipeline falls back to point density and warns that this is unreliable.
- The NDVI raster is single-band, in the same CRS as the LAS (or an equivalent one).

## 8. Installation

```bash
git clone https://github.com/econetlabcide/tif-las-registration.git
cd tif-las-registration

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .                     # REQUIRED for the scripts in scripts/ that import the package
pip install -r requirements-optional.txt   # optional: pycpd (CPD), torch+kornia (LoFTR)
```

If `rasterio` fails to install on your system, install it from conda-forge (`conda install -c conda-forge rasterio`).

## 9. Configuration (environment variables)

The project needs **no environment variables or credentials** (which is why there is no `.env.example`). On Windows, to keep accented characters in the logs from failing, use `set PYTHONIOENCODING=utf-8` (`run_combos.py` already sets it when it launches the pipeline).

## 10. Running it

```bash
python -m tif_las_registration.pipeline \
    --tif ndvi_preburn.tif --las preburn.las --out preburn_fusion.las \
    --viz-dir viz_preburn --assume-las-crs EPSG:32630
# equivalent after `pip install -e .`:  tif-las-registration --tif ... --las ... --out ...
```

One campaign per run. The exit code is **2** if quality control rejects the registration (no LAS is written). Main options (`--help` lists them all):

| Option | Effect |
|---|---|
| `--viz-dir DIR` | Writes the control figures (00a … 17). |
| `--assume-las-crs EPSG:xxxx` | CRS to assume if the LAS does not declare one (**you are responsible for it being correct**). |
| `--allow-crs-mismatch` | Carries on with non-equivalent CRSs (e.g. ETRS89 vs WGS84) without disabling the other checks. |
| `--coarse-gsd`, `--coarse-search-margin`, `--fine-gsd` | Resolution and search margin of the coarse and fine stages. |
| `--detector {akaze,orb}` | Feature detector for tile matching. **It depends on OpenCV**: 4.x ships AKAZE, 5.x does not and falls back to ORB. Set it here to reproduce results (finding H2, section 13). |
| `--n-tiles-x/-y`, `--spatial-consistency-cell`, `--max-tile-std-m` | Tiles and spatial-consistency threshold. |
| `--use-blob-correspondences` (+ `--blob-*`) | Matching by vegetation patches (post-burn). |
| `--tif-threshold-mode`, `--las-threshold-mode`, `--las-signal` | Thresholding and LAS signal (`greenness` / `warmth`). |
| `--try-cpd`, `--apply-cpd` | CPD: competes with the chosen model / is forced. |
| `--outlier-mad-thresh`, `--outlier-min-abs-m`, `--outlier-max-abs-m` | Gross-outlier rejection. |
| `--ms-blue/green/red/rededge/nir` | Adds the bands as `ms_*` extra dimensions of the LAS. |
| `--export-all-models` | One LAS per candidate model (`…__modelo_<name>.las`). |
| `--force` / `--skip-correction` | Carry on despite an unreliable QC verdict (rejected model) / assign NDVI with no correction (identity). |
| `--keep-original-xy` | Option B: does not overwrite X,Y (this also disables the `ms_*` bands). |
| `--interpolacion {bilinear,nearest}` | Raster sampling. |

**Campaign parameters used in the study** (as launched by `scripts/run_combos.py`): common `--fine-gsd 0.09 --coarse-gsd 0.4 --n-tiles-x 5 --n-tiles-y 5 --max-tile-std-m 0.2 --try-cpd`; pre-burn `--coarse-search-margin 10`; recovery `--coarse-search-margin 20`; post-burn `--coarse-search-margin 60 --use-blob-correspondences --spatial-consistency-cell 30 --blob-min-area-m2 0.1 --blob-min-solidity 0.3 --blob-distance-tolerance-m 1.5 --outlier-max-abs-m 0.7`.

**Output.** The fused LAS contains the extra dimensions `raster_value` (NDVI, float32; sentinel `-9999`) and `ndvi_qa_flag` (uint8: `0` valid · `1` no raster coverage · `2` outside [−1, 1]), plus a `FUSION_RASTER` VLR with the applied model and its metrics. **Filter on `ndvi_qa_flag == 0` before computing statistics.** By default X,Y are already corrected (Option A); Z is never modified.

## 11. Usage examples

```bash
# 1) Pre-burn / recovery (AKAZE-ORB per tile)
python -m tif_las_registration.pipeline --tif pre_ndvi.tif --las pre.las --out pre_fusion.las \
    --viz-dir viz_pre --fine-gsd 0.09 --n-tiles-x 5 --n-tiles-y 5 --max-tile-std-m 0.2 \
    --try-cpd --coarse-search-margin 10 --assume-las-crs EPSG:32630

# 2) Post-burn (surviving-vegetation patches)
python -m tif_las_registration.pipeline --tif post_ndvi.tif --las post.las --out post_fusion.las \
    --viz-dir viz_post --use-blob-correspondences --coarse-search-margin 60 \
    --spatial-consistency-cell 30 --blob-min-area-m2 0.1 --blob-min-solidity 0.3 \
    --blob-distance-tolerance-m 1.5 --outlier-max-abs-m 0.7

# 3) Adding the five multispectral bands
python -m tif_las_registration.pipeline ... --ms-blue b.tif --ms-green g.tif --ms-red r.tif \
    --ms-rededge re.tif --ms-nir nir.tif

# 4) Point-density sensitivity analysis (20/40/60/80 %)
python scripts/subsample_las.py pre.las pre_20.las 0.20

# 5) Independent check of the offset (does not use the pipeline)
python scripts/check_offset.py --las pre.las --tif pre_ndvi.tif --radius 40 --test=-1.6,21.2

# 6) Band combinations -> pipeline per combination -> comparison table
python scripts/make_band_combos.py --blue b.tif --green g.tif --red r.tif --rededge re.tif --nir nir.tif \
    --out-dir combos/pre --prefix pre
python scripts/run_combos.py --campaign preburn --project-dir . --las pre.las \
    --combos-dir combos/pre --prefix pre --baseline-tif pre_ndvi.tif --out-root results/combos
```

### Analysis and figure scripts

These scripts are not part of the pipeline. They reuse its outputs to study how sensitive the result is to its parameters, to the transformation model, to the layer used for the registration and to the point density, and to draw the corresponding figures. Paths are examples: pass your own. `--letters` adds the panel letters (a), (b), (c) to the figures.

```bash
# 7) Parameter sensitivity: one parameter, one campaign. Every variant runs the whole pipeline and the logs are
#    gathered in sweeps/pre/sweep_<preset>.csv (--skip-existing reuses the runs that already finished)
python scripts/param_sweep.py --preset fine_gsd --campaign preburn --tif pre_ndvi.tif --las pre.las \
    --out-dir sweeps/pre --skip-existing
#    Presets: fine_gsd coarse_gsd coarse_trust min_area_px n_tiles ransac_px tile_overlap orb_nfeatures blob_k
#    blob_tol blob_solidity blob_area blob_ecc outlier_mad outlier_floor outlier_cap split_seed val_fraction
#    cpd_try qc_cell density blob_vs_orb (the docstring of param_sweep.py lists the variants of each one)
python scripts/param_sweep.py --preset density --campaign postburn --tif post_ndvi.tif --las post.las --out-dir sweeps/post

# 8) Which model the parsimony rule would choose for other tolerance factors tau (reads existing logs)
python scripts/tau_from_logs.py sweeps/pre --taus 1,1.05,1.1,1.25,1.5

# 9) Effect of the transformation model: one fused LAS per model (translation, rigid, similarity, affine, CPD)
python -m tif_las_registration.pipeline --tif pre_ndvi.tif --las pre.las --out results/models/preburn_final.las \
    --viz-dir results/models/preburn --try-cpd --export-all-models   # plus the options of example 1; repeat per campaign
python scripts/discussion_analysis.py --only models --root results/models --out results/discussion_models
python scripts/figure_model_differences.py --root results/discussion_models --letters
python scripts/figure_cpd_extent.py --root results/models --out results/discussion_models --letters
python scripts/figure_models.py --combos-root results/combos --out figures/fig_models.png

# 10) Registration layer: run example 6 for every campaign, then compare the layers. The TIFs of each campaign
#     must start with 1_ (pre-burn), 2_ (post-burn) or 3_ (recovery) in the folder given to --tif-dir
python scripts/layer_sensitivity.py --combos-root results/combos --tif-dir tifs \
    --out-dir results/layer_sensitivity --n 100000
python scripts/figure_layer_summary.py --combos results/combos --out figures --letters \
    --disp results/layer_sensitivity/layer_sensitivity_displacement.csv
python scripts/figure_layer_ndvi.py --out figures/fig_layer_ndvi.png \
    --csv results/layer_sensitivity/layer_sensitivity_ndvi_by_height_class.csv
python scripts/figure_offset_surface.py --combos-root results/combos --tif-dir tifs --out figures/fig_offset_surface.png

# 11) Correspondences used in the fit, the three campaigns in one figure: capture (slow, once per campaign), then plot
python scripts/figure_correspondences.py capture --campaign preburn --tif pre_ndvi.tif --las pre.las \
    --out figures/corr_preburn.npz                                  # same for postburn and recovery
python scripts/figure_correspondences.py plot --pre figures/corr_preburn.npz --post figures/corr_postburn.npz \
    --recov figures/corr_recovery.npz --las-pre pre.las --las-post post.las --las-recov recov.las \
    --letters --out figures/fig_correspondences.png

# 12) NDVI by vertical layer and height, from the three fused clouds
python scripts/discussion_analysis.py --only temporal --las-pre pre_fusion.las --las-post post_fusion.las \
    --las-recovery recovery_fusion.las --out results/discussion_temporal
python scripts/figure_vertical.py --cache results/discussion_temporal/cache_temporal.npz --out-dir figures --letters

# 13) Top view of an original cloud against the cropped cloud
python scripts/plot_crop_comparison.py --original original.las --cropped cropped.las --out crop.png

# 14) Residual shift per cell (spatial consistency criterion of the QC), the three campaigns in one figure.
#     Needs qc_cell_consistency.csv (written by the pipeline with --viz-dir) and the output of example 11
python scripts/figure_qc_cells.py --models-root results/models --corr-dir figures --cell-m 15 30 15 \
    --out figures/fig_qc_cells.png

# 15) Displacement applied to the point cloud (before/after the registration): map per campaign and zoom
python scripts/figure_displacement_map.py --campaign "Pre-burn" pre_before.las pre_after.las \
    --campaign "Post-burn" post_before.las post_after.las --campaign "Recovery" rec_before.las rec_after.las \
    --out figures/fig_displacement_map.png
python scripts/figure_displacement_zoom.py --campaign "Pre-burn" pre_before.las pre_after.las pre_ndvi.tif \
    --campaign "Post-burn" post_before.las post_after.las post_ndvi.tif \
    --campaign "Recovery" rec_before.las rec_after.las recov_ndvi.tif \
    --center 685726 4372537 --size 22 --out-zoom figures/fig_displacement_zoom.png

# 16) Sensitivity of the vegetation indices to the burn and saturation in pre-burn (needs the band GeoTIFFs)
python scripts/index_sensitivity.py --tif-dir tifs --las-pre pre.las --las-post post.las --las-recov recov.las \
    --out-dir results/index_sensitivity

# 17) LoFTR check on the three campaigns in one figure (needs torch and kornia the first time; the matches are
#     cached in --cache-dir, so the figure can then be redrawn without them)
python scripts/loftr_figure_3panel.py --pre-tif pre_ndvi.tif --pre-las pre.las --post-tif post_ndvi.tif \
    --post-las post.las --recov-tif recov_ndvi.tif --recov-las recov.las --cache-dir results/loftr/cache3 \
    --out results/loftr
```

`discussion_analysis.py` looks for LAS files whose name starts with `pre`/`post`/`recovery` and contains `final` (the chosen model, e.g. `preburn_final.las`, and the `…__modelo_<traslacion|rigido|similitud|afin|cpd_no_rigido>.las` files from `--export-all-models`); if it cannot find them, pass them with `--las-pre/--las-post/--las-recovery`.

### Reproducing the manuscript

This section links each result of the manuscript ("Embedding multispectral data in LiDAR point clouds from UAS for prescribed fires in Mediterranean areas") to the commands documented above. The input data are archived at <https://doi.org/10.5281/zenodo.25378884> and this code at <https://doi.org/10.5281/zenodo.25484726>.

**Input data.** Download the input dataset and arrange it as follows. The scripts take every path as an argument, so any other layout also works, except that the GeoTIFFs given to `--tif-dir` must start with `1_` (pre-burn), `2_` (post-burn) or `3_` (recovery).

```text
INPUT/
├── PRE1234DEFINITIVO.las   POST1234DEFINITIVO.las   RECOV1234DEFINITIVO.las   # cropped point clouds with RGB
└── TIF/                    # per campaign: NDVI and the five reflectance bands (blue, green, red, red edge, nir)
    ├── 1_<name>_ndvi.tif  1_<name>_blue.tif  ...    # pre-burn
    ├── 2_<name>_ndvi.tif  2_<name>_blue.tif  ...    # post-burn
    └── 3_<name>_ndvi.tif  3_<name>_blue.tif  ...    # recovery
tif-las-registration/       # this repository
```

**Requirements.** Install as in section 8, including `requirements-optional.txt` (CPD, and LoFTR which needs `torch` and `kornia`). Each point cloud has 63-67 million points: budget several GB of RAM, and about 1.3 GB of extra disk per cloud for the five-band outputs.

**Settings of the study.** All runs of the study used OpenCV 5.1.0, which has no AKAZE, so the effective feature detector was ORB (the logs state it). With OpenCV 4.x the default detector is AKAZE (examples 1 and 2 leave it unpinned), so pass `--detector orb` to obtain the same results; `scripts/run_combos.py` does not pass the option, so for the layer analysis use OpenCV 5.x or add it to the command built in that script. The final registrations of the three campaigns, run from the root of this repository (replace `<name>` with the file names of the dataset; the log of each run is the source of Tables 5-8):

```bash
COMMON="--fine-gsd 0.09 --coarse-gsd 0.4 --n-tiles-x 5 --n-tiles-y 5 --max-tile-std-m 0.2 \
        --try-cpd --detector orb --export-all-models --assume-las-crs EPSG:32630"
mkdir -p results/models/preburn results/models/postburn results/models/recovery

python -m tif_las_registration.pipeline --tif INPUT/TIF/1_<name>_ndvi.tif --las INPUT/PRE1234DEFINITIVO.las \
    --out results/models/preburn_final.las --viz-dir results/models/preburn $COMMON \
    --coarse-search-margin 10 > results/models/preburn/log.txt 2>&1

python -m tif_las_registration.pipeline --tif INPUT/TIF/2_<name>_ndvi.tif --las INPUT/POST1234DEFINITIVO.las \
    --out results/models/postburn_final.las --viz-dir results/models/postburn $COMMON \
    --coarse-search-margin 60 --use-blob-correspondences --spatial-consistency-cell 30 \
    --blob-min-area-m2 0.1 --blob-min-solidity 0.3 --blob-distance-tolerance-m 1.5 \
    --outlier-max-abs-m 0.7 > results/models/postburn/log.txt 2>&1

python -m tif_las_registration.pipeline --tif INPUT/TIF/3_<name>_ndvi.tif --las INPUT/RECOV1234DEFINITIVO.las \
    --out results/models/recovery_final.las --viz-dir results/models/recovery $COMMON \
    --coarse-search-margin 20 > results/models/recovery/log.txt 2>&1
```

The five reflectance bands are added either with the `--ms-*` options (example 3) or to the final clouds with
`python -m tif_las_registration.band_fusion --las results/models/preburn_final.las --blue ... --green ... --red ... --rededge ... --nir ... --ndvi-tif ... --out results/models/preburn_final_5bands.las`.

**From the manuscript to the commands.**

| Manuscript | Content | How to obtain it |
|---|---|---|
| Sections 4.1-4.2, Tables 5-8 | Coarse registration, correspondences, model selection, quality control | Logs of the three runs above |
| Fig. 5 | Correspondences used in the fit | Example 11 |
| Fig. 6 (and LoFTR figures in 4.1.2) | Independent LoFTR check | Example 17 |
| Fig. 7 | Validation RMSE and P95 of the models | Example 9 (`figure_models.py`) |
| Fig. 8 | Model selected as a function of the tolerance tau | Example 8 (`tau_from_logs.py`) |
| Section 4.3, Table 9, Figs. 9-10 | Effect of the transformation model | Example 9 |
| Section 4.4, Table 10, Figs. 11-12 | Alternative registration layers | Examples 6 and 10 |
| Section 4.5, Table 11 | Sensitivity to point density | Example 7 (`--preset density`, once per campaign) |
| Section 4.6, Table 12, Figs. 13-15 | NDVI by vertical layer and height | Example 12 |

Random choices are fixed: the train/validation split and the RANSAC use seed 0 by default (`split_seed` in `param_sweep.py`), the point-density subsets use seed 42 (`subsample_las.py`) and the sampling of the layer analysis uses `--seed` 0. The figures of the article were typeset for the journal (typeface, sizes, panel letters) and, for Fig. 10, reduced to the map row; the scripts reproduce the underlying data and plots.

## 12. Tests and validation

```bash
pip install -r requirements-dev.txt
pytest                       # ~5 s; 63 fast tests (+1 intentional xfail)
pytest -m slow -o addopts="" # end to end with full synthetic data (~25 s, ~1 GB RAM)
```

The checks were run on synthetic data only (pytest, ruff, an end-to-end run, and a comparison of the code before and after translation to British English). Not validated here: real data, Python 3.10, Windows/macOS, the GitHub Actions CI, and `loftr_*` (they need `torch` + `kornia`).

## 13. Current development status

- Complete pipeline operational for the study's three campaigns (according to its authors' records; the definitive figures for each campaign are those in the final logs and in the paper, not in this README).
- Covered by tests: model fitting, coarse registration, patch matching, spatial consistency, ICP, CPD, shape filters, QC, NDVI and band fusion (LAS read/write), the CLI, and end-to-end execution.
- **Open findings:** H1 (`model_fitting.fit_affine` converts UTM coordinates to `float32`, which gives 0.5 m resolution in northing; deliberately left unfixed so as not to alter reported results) and H2 (the detector depends on the OpenCV version: 4.x has AKAZE, 5.x falls back to ORB; use `--detector` and record which one your final runs used).


