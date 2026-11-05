"""NDVI histogram of a GeoTIFF (e.g. the post-burn campaign).

Usage:
    python histograma.py --tif ndvi_postburn.tif --out ndvi_histogram_postburn.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tif", required=True, help="NDVI GeoTIFF")
    ap.add_argument("--out", required=True, help="Output PNG")
    ap.add_argument("--title", default="NDVI histogram — post-burn")
    a = ap.parse_args()

    with rasterio.open(a.tif) as r:
        d = r.read(1)
    d = d[np.isfinite(d)]

    plt.hist(d, bins=80)
    plt.xlabel("NDVI")
    plt.ylabel("Number of pixels")
    plt.title(a.title)
    plt.savefig(a.out)
    print("Saved.")


if __name__ == "__main__":
    main()
