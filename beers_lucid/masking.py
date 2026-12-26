"""Reference images for masked image-to-image, built like the official training data.

``transfusion_task_encoder.py`` (``_sample_masked_i2i_mask`` / ``_encode_masked_i2i``) samples
the mask on 32-pixel tokens and replaces masked patches by N(0, 1) noise in normalised pixel
space, the distribution flow matching starts from.  ``random``, ``box`` and ``outpaint`` are its
three shapes; ``center`` and other cell sizes are additions of this project.
"""

import math
import random

import numpy as np

from beers_lucid.config import MERGE, PIXEL_DIM
from beers_lucid.processing import Patches

MODES = ("random", "box", "outpaint", "center")
CELLS = {16: 0.5, 32: 1, 64: 2, 128: 4}  # pixels: merged tokens per side
DEFAULT_CELL = 64


def _rectangle(
    rng: random.Random, mh: int, mw: int, area: float
) -> tuple[slice, slice]:
    """A random rectangle of about ``area`` cells with an aspect ratio of 1/3 to 3."""
    aspect = math.exp(rng.uniform(math.log(1 / 3), math.log(3)))
    h = min(mh, max(1, round(math.sqrt(area * aspect))))
    w = min(mw, max(1, math.ceil(area / h)))
    h = min(mh, max(h, math.ceil(area / w)))
    top, left = rng.randint(0, mh - h), rng.randint(0, mw - w)
    return slice(top, top + h), slice(left, left + w)


def sample_mask(
    h: int, w: int, mode: str, ratio: float, seed: int, cell: int = DEFAULT_CELL
) -> np.ndarray:
    """``(h, w)`` over 16-pixel patches, ``True`` where the image is hidden."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if cell not in CELLS:
        raise ValueError(f"cell must be one of {tuple(CELLS)}, got {cell}")
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"the mask ratio must be in (0, 1], got {ratio}")
    if ratio >= 1.0:
        return np.ones((h, w), dtype=bool)
    rng = random.Random(seed)
    if mode == "random":
        c = int(CELLS[cell] * MERGE)
        gh, gw = math.ceil(h / c), math.ceil(w / c)
        cells = np.zeros(gh * gw, dtype=bool)
        cells[rng.sample(range(gh * gw), max(1, round(ratio * gh * gw)))] = True
        return cells.reshape(gh, gw).repeat(c, axis=0).repeat(c, axis=1)[:h, :w]
    mh, mw = h // MERGE, w // MERGE
    n = mh * mw
    mask = np.zeros((mh, mw), dtype=bool)
    if mode == "box":
        mask[_rectangle(rng, mh, mw, ratio * n)] = True
    elif mode == "outpaint":
        mask[:] = True
        if (1 - ratio) * n >= 1:
            mask[_rectangle(rng, mh, mw, (1 - ratio) * n)] = False
    else:
        side = math.sqrt(ratio)
        bh, bw = max(1, round(mh * side)), max(1, round(mw * side))
        top, left = (mh - bh) // 2, (mw - bw) // 2
        mask[top : top + bh, left : left + bw] = True
    return mask.repeat(MERGE, axis=0).repeat(MERGE, axis=1)


def apply_mask(image: Patches, mask: np.ndarray, seed: int) -> Patches:
    """Replace the masked patches by unit Gaussian noise."""
    data, hidden = image.data.copy(), mask.reshape(-1)
    noise = np.random.default_rng(seed).standard_normal(
        (int(hidden.sum()), PIXEL_DIM), dtype=np.float32
    )
    data[hidden] = noise
    return Patches(data, image.h, image.w)
