"""Geometry of zoom and re-decode: square windows around a coarse mask, cut from the native picture.

Shared by the ``routed`` model (``model.zoom_factor``) and ``scripts/zoom_probe.py`` /
``scripts/zoom_fuse.py``, so that the end-to-end evaluation cuts exactly the windows that were studied
offline. Boxes are ``(x0, y0, side)`` in pixels of the square evaluation frame (512 px in MVSS-v1).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image

FRAME = 512
MIN_SIDE = 0.25  # never zoom more than 4x
Box = Tuple[int, int, int]


def mask_bbox(mask: np.ndarray) -> Tuple[float, float, float, float]:
    """``(x0, y0, x1, y1)`` of a non-empty mask, normalised to [0, 1]."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h


def square_box(x0: float, y0: float, x1: float, y1: float, factor: float, min_side: float = MIN_SIDE,
               frame: int = FRAME) -> Box:
    """Square (in normalised coordinates) box ``factor`` times the given one, kept inside the image."""
    side = float(np.clip(max(x1 - x0, y1 - y0) * factor, min_side, 1.0))
    left = float(np.clip((x0 + x1) / 2 - side / 2, 0.0, 1.0 - side))
    top = float(np.clip((y0 + y1) / 2 - side / 2, 0.0, 1.0 - side))
    px = int(np.ceil(side * frame))
    return min(int(left * frame), frame - px), min(int(top * frame), frame - px), px


def cut(picture: Image.Image, box: Box, size: int, frame: int = FRAME) -> Image.Image:
    """``box`` of ``picture`` (any resolution) resized to ``size x size``."""
    x0, y0, side = box
    sx, sy = picture.width / frame, picture.height / frame
    return picture.resize((size, size), Image.BILINEAR, box=(x0 * sx, y0 * sy, (x0 + side) * sx, (y0 + side) * sy))
