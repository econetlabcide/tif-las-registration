"""
loftr_diagnostic.py

STANDALONE DIAGNOSTIC — NOT part of the main pipeline yet.

Tests whether LoFTR (deep-learning image matching,
kornia.feature.LoFTR) finds reasonable correspondences between the TIF
NDVI and a colour reconstruction of the LAS, in scenes where ORB/AKAZE
(based on texture corners) are already known to fail (post-burn).

Why this differs from ORB: ORB needs discrete, repeatable "corners".
LoFTR is a DENSE/semi-dense matcher trained end-to-end
to find correspondences even between images of very different appearance
(it works well, for example, between a day photo and a night photo of the
same scene) — it does not depend on sharp corners being present, so it might
work better on a scene dominated by burn texture, where
ORB finds no reliable structure.

This script does NOT apply any transformation nor write any LAS — it only
extracts correspondences and draws them, to decide WHETHER it is worth
integrating into the main pipeline before investing time in that.

Requires:
    pip install torch kornia
    (the first run downloads the pretrained LoFTR weights,
    ~45 MB, an internet connection is needed only once)

Usage:
    python loftr_diagnostic.py --tif postquema_ndvi.tif --las postquema.las \
        --out-dir diagnostico_loftr --confianza-min 0.3
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rasterio
from rasterio.warp import reproject, Resampling

import torch
import kornia.feature as KF

from tif_las_registration.grid_utils import make_grid
from tif_las_registration.las_representations import _scatter_stats_chunked


def _to_loftr_tensor(img_2d: np.ndarray) -> torch.Tensor:
    """Normalises to [0,1], crops to a size that is a multiple of 8 (a LoFTR
    requirement) and returns a (1,1,H,W) tensor."""
    img = img_2d.astype(np.float32)
    finite = img[np.isfinite(img)]
    lo, hi = np.percentile(finite, [1, 99]) if finite.size else (0, 1)
    if hi <= lo:
        hi = lo + 1.0
    img = np.clip((img - lo) / (hi - lo), 0, 1)
    img = np.nan_to_num(img, nan=0.0)

    h, w = img.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    img = img[:h8, :w8]

    return torch.from_numpy(img).float()[None, None, :, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tif", required=True)
    parser.add_argument("--las", required=True)
    parser.add_argument("--out-dir", default="diagnostico_loftr")
    parser.add_argument("--gsd", type=float, default=0.15,
                         help="Resolution (m/px) of the images passed to LoFTR. "
                              "It need not be as fine as for ORB — LoFTR works "
                              "better with moderately sized images (hundreds to a few "
                              "thousand pixels per side), not with giant grids.")
    parser.add_argument("--confianza-min", type=float, default=0.3,
                         help="Only correspondences with LoFTR confidence above this "
                              "value (0-1) are shown/counted.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading LAS bounds...")
    import laspy
    with laspy.open(args.las) as f:
        header = f.header
        las_bounds = (header.mins[0], header.mins[1], header.maxs[0], header.maxs[1])

    grid = make_grid(las_bounds, gsd=args.gsd, pad=5.0)
    print(f"Grid: {grid.width}x{grid.height} px @ {args.gsd} m/px")

    print("Reading NDVI from the TIF onto that grid...")
    with rasterio.open(args.tif) as src:
        nodata = src.nodatavals[0]
        ndvi_grid = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1), destination=ndvi_grid,
            src_transform=src.transform, src_crs=src.crs, src_nodata=nodata,
            dst_transform=grid.transform, dst_crs=src.crs, dst_nodata=np.nan,
            resampling=Resampling.bilinear)

    print("Reconstructing the mean colour of the LAS on that same grid...")
    density, has_data, mean_rgb = _scatter_stats_chunked(args.las, grid, chunk_size=2_000_000)
    if mean_rgb is None:
        print("ERROR: this LAS has no embedded RGB, cannot continue.")
        return 1
    las_gray = mean_rgb.mean(axis=-1)  # simple grey = average of the channels

    print("Preparing tensors for LoFTR...")
    t_tif = _to_loftr_tensor(ndvi_grid)
    t_las = _to_loftr_tensor(las_gray)
    print(f"TIF size: {tuple(t_tif.shape[-2:])} | LAS size: {tuple(t_las.shape[-2:])}")

    # LoFTR needs both images to have the SAME size
    h = min(t_tif.shape[-2], t_las.shape[-2])
    w = min(t_tif.shape[-1], t_las.shape[-1])
    t_tif = t_tif[..., :h, :w]
    t_las = t_las[..., :h, :w]

    print("Loading LoFTR ('outdoor' pretrained weights, the first time it downloads ~45 MB)...")
    matcher = KF.LoFTR(pretrained="outdoor")
    matcher.eval()
    # The downloaded weights sometimes load as float64 (Double); our images are
    # float32 (Float) — without this, PyTorch gives "expected scalar type Double but found Float".
    matcher = matcher.float()

    print("Running the matcher (it can take a long time on CPU, be patient)...")
    with torch.no_grad():
        out = matcher({"image0": t_tif, "image1": t_las})

    kp_tif = out["keypoints0"].cpu().numpy()
    kp_las = out["keypoints1"].cpu().numpy()
    conf = out["confidence"].cpu().numpy()

    print(f"Total correspondences found: {len(kp_tif)}")
    mask_conf = conf >= args.confianza_min
    print(f"Correspondences with confidence >= {args.confianza_min}: {mask_conf.sum()}")

    kp_tif_f = kp_tif[mask_conf]
    kp_las_f = kp_las[mask_conf]
    conf_f = conf[mask_conf]

    # World coordinates, so they can be used later in model_fitting.py if this works
    x_tif_world, y_tif_world = grid.pixel_to_world(kp_tif_f[:, 0], kp_tif_f[:, 1])
    x_las_world, y_las_world = grid.pixel_to_world(kp_las_f[:, 0], kp_las_f[:, 1])
    np.save(os.path.join(args.out_dir, "correspondencias_mundo.npy"),
            {"xy_tif": np.stack([x_tif_world, y_tif_world], axis=1),
             "xy_las": np.stack([x_las_world, y_las_world], axis=1),
             "confianza": conf_f}, allow_pickle=True)

    print(f"Saved: {args.out_dir}/correspondencias_mundo.npy")

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    axes[0].imshow(t_tif[0, 0].numpy(), cmap="RdYlGn")
    axes[0].scatter(kp_tif_f[:, 0], kp_tif_f[:, 1], s=8, c=conf_f, cmap="viridis")
    axes[0].set_title(f"TIF NDVI — {mask_conf.sum()} LoFTR points (colour = confidence)")
    axes[0].axis("off")

    axes[1].imshow(t_las[0, 0].numpy(), cmap="gray")
    axes[1].scatter(kp_las_f[:, 0], kp_las_f[:, 1], s=8, c=conf_f, cmap="viridis")
    axes[1].set_title(f"LAS (reconstructed colour) — {mask_conf.sum()} LoFTR points")
    axes[1].axis("off")

    fig.tight_layout()
    out_path = os.path.join(args.out_dir, "loftr_correspondencias.png")
    fig.savefig(out_path, dpi=130)
    print(f"Image saved: {out_path}")

    print()
    print("=== NEXT STEP ===")
    print("Look at the image. If the high-confidence points (light colours) fall on the")
    print("SAME real structures in both panels (same path crossing, same vegetation")
    print("island, same building...), LoFTR IS finding something real and it is worth")
    print("integrating into the main pipeline. If the points are scattered with no")
    print("apparent relation between the two panels, it adds nothing over ORB.")


if __name__ == "__main__":
    exit(main() or 0)
