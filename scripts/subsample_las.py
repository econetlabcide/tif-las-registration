"""
Generates a reduced copy of a LAS, keeping a random percentage
of the original points (fixed seed, so that the result is
reproducible between runs).

Usage:
    python subsample_las.py input.las output.las 0.20
"""
import sys
import numpy as np
import laspy

def subsample(in_path, out_path, fraction, seed=42):
    las = laspy.read(in_path)
    n_total = len(las.points)
    n_keep = int(round(n_total * fraction))

    rng = np.random.default_rng(seed)
    idx = rng.choice(n_total, size=n_keep, replace=False)
    idx.sort()  # keeping the order helps writing, it is not mandatory

    las.points = las.points[idx]
    las.write(out_path)
    print(f"{in_path} -> {out_path}: {n_total:,} -> {n_keep:,} points ({fraction*100:.0f}%)")

if __name__ == "__main__":
    in_path, out_path, fraction = sys.argv[1], sys.argv[2], float(sys.argv[3])
    subsample(in_path, out_path, fraction)