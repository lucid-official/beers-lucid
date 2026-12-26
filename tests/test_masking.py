"""Masks for image completion (no model)."""

import numpy as np
import pytest

from beers_lucid.masking import CELLS, MODES, apply_mask, sample_mask
from beers_lucid.processing import Patches


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ratio", [0.3, 0.5, 0.75])
def test_ratio_and_seed(mode, ratio):
    mask = sample_mask(32, 32, mode, ratio, seed=1)
    assert mask.shape == (32, 32) and mask.dtype == bool
    assert abs(mask.mean() - ratio) < 0.08
    np.testing.assert_array_equal(mask, sample_mask(32, 32, mode, ratio, seed=1))
    if mode != "center":
        assert (mask != sample_mask(32, 32, mode, ratio, seed=2)).any()


@pytest.mark.parametrize("cell", CELLS)
def test_random_cells(cell):
    """Every cell is hidden or shown as a whole, and exactly the asked share is hidden."""
    c = cell // 16
    mask = sample_mask(32, 48, "random", 0.5, seed=3, cell=cell)
    blocks = (
        mask.reshape(32 // c, c, 48 // c, c).transpose(0, 2, 1, 3).reshape(-1, c * c)
    )
    assert (blocks.all(1) | ~blocks.any(1)).all()
    assert blocks[:, 0].sum() == round(0.5 * len(blocks))


@pytest.mark.parametrize("h,w", [(2, 2), (6, 10), (38, 22)])
@pytest.mark.parametrize("mode", MODES)
def test_odd_grids(h, w, mode):
    assert sample_mask(h, w, mode, 0.5, seed=0).shape == (h, w)


def test_full_and_invalid():
    assert sample_mask(4, 4, "random", 1.0, 0).all()
    for bad in ({"mode": "x"}, {"ratio": 0.0}, {"ratio": 1.1}, {"cell": 48}):
        with pytest.raises(ValueError):
            sample_mask(4, 4, **({"mode": "random", "ratio": 0.5, "seed": 0} | bad))


def test_fill_is_unit_noise():
    image = Patches(np.full((1024, 768), 0.25, np.float32), 32, 32)
    mask = sample_mask(32, 32, "random", 0.5, seed=0)
    out = apply_mask(image, mask, seed=0).data
    hidden = mask.reshape(-1)
    assert (out[~hidden] == 0.25).all() and (image.data == 0.25).all()
    assert abs(out[hidden].mean()) < 0.01 and abs(out[hidden].std() - 1) < 0.01
