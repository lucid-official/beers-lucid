"""The token sampler's rules, on logits small enough to work out by hand (no model)."""

import numpy as np
import pytest

import lucid
from beers_lucid.sampling import TokenSampler

LOGITS = np.log(np.array([0.5, 0.25, 0.15, 0.07, 0.03], np.float32))


def draws(n=300, seen=(), **options) -> np.ndarray:
    lucid.manual_seed(0)
    options = {"temperature": 1.0, "top_p": 1.0, "top_k": 0} | options
    pick, logits = TokenSampler(**options), lucid.tensor(LOGITS, device="metal")
    return np.bincount([pick(logits, list(seen)) for _ in range(n)], minlength=5) / n


def test_distribution():
    np.testing.assert_allclose(draws(), np.exp(LOGITS), atol=0.08)


def test_top_k():
    np.testing.assert_allclose(draws(top_k=2), [2 / 3, 1 / 3, 0, 0, 0], atol=0.08)


@pytest.mark.parametrize("top_p,kept", [(0.4, 1), (0.6, 2), (0.8, 3)])
def test_top_p(top_p, kept):
    """The token that crosses the threshold stays."""
    assert (draws(top_p=top_p) > 0).tolist() == [i < kept for i in range(5)]


def test_repetition_penalty():
    """Negative logits are multiplied, so token 0 falls behind token 1."""
    pick = TokenSampler(top_k=1, repetition_penalty=5.0)
    logits = lucid.tensor(LOGITS, device="metal")
    assert pick(logits, []) == 0 and pick(logits, [0, 0]) == 1


def test_greedy_and_invalid():
    logits = lucid.tensor(LOGITS, device="metal")
    assert TokenSampler(do_sample=False)(logits, []) == 0
    assert TokenSampler(temperature=0.0)(logits, []) == 0
    for bad in ({"top_p": 0.0}, {"top_k": -1}, {"repetition_penalty": 0.0}):
        with pytest.raises(ValueError):
            TokenSampler(**bad)
