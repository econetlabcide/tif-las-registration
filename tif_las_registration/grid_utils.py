"""
Shared grid utilities.

Both the 2D representation of the TIF and the 2D representation of the LAS
are ALWAYS built on the same grid (same origin, same resolution, same
size), defined here. This avoids any resampling/alignment ambiguity when
comparing the two representations: a shift of "N pixels" on this grid means
exactly the same thing for both sources.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from affine import Affine


@dataclasses.dataclass
class RegGrid:
    transform: Affine
    width: int
    height: int
    gsd: float

    @property
    def shape(self):
        return (self.height, self.width)

    def world_to_pixel(self, xs: np.ndarray, ys: np.ndarray):
        cols, rows = (~self.transform) * (xs, ys)
        return cols, rows

    def pixel_to_world(self, cols: np.ndarray, rows: np.ndarray):
        xs, ys = self.transform * (cols, rows)
        return xs, ys


def make_grid(bounds: tuple, gsd: float, pad: float = 0.0) -> RegGrid:
    """Builds a grid covering `bounds` (xmin,ymin,xmax,ymax) at resolution
    `gsd`, with a margin `pad` in metres on each side.

    The margin matters in the coarse registration stage: if the real shift
    is several metres and no margin is left, phase correlation can "fall
    off" the grid or suffer circular FFT edge effects. With `pad` >= the
    maximum expected shift, both representations fit entirely inside the
    grid even before anything is corrected.
    """
    xmin, ymin, xmax, ymax = bounds
    xmin -= pad
    xmax += pad
    ymin -= pad
    ymax += pad
    width = int(np.ceil((xmax - xmin) / gsd))
    height = int(np.ceil((ymax - ymin) / gsd))
    transform = Affine(gsd, 0.0, xmin, 0.0, -gsd, ymax)
    return RegGrid(transform=transform, width=width, height=height, gsd=gsd)
