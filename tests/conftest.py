"""Golden tensors and the models they are compared with.

``BEERS_DTYPE=fp32|bf16`` picks the precision of the port (default ``fp32``); the golden
side is always the original code in float32 on the CPU.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open

import lucid

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "golden"
WEIGHTS = ROOT / "weights" / "Beers-base"
DTYPE = os.environ.get("BEERS_DTYPE", "fp32")
TOLERANCE = {"fp32": 1e-3, "bf16": 2e-2}[DTYPE]


class Golden:
    """One recorded case: ``g["name"]`` is an array, ``g.meta`` what was asked for."""

    def __init__(self, case: str) -> None:
        self.file = safe_open(GOLDEN / f"{case}.safetensors", framework="numpy")
        self.meta = json.loads(self.file.metadata()["json"])

    def __getitem__(self, name: str) -> np.ndarray:
        return self.file.get_tensor(name)

    def tensor(self, name: str) -> lucid.Tensor:
        return lucid.tensor(self[name], device="metal")

    def ids(self, name: str) -> list[int]:
        return [int(i) for i in self[name].reshape(-1)]


@pytest.fixture(autouse=True)
def free_buffers():
    """Return freed Metal buffers after each test: every shape would otherwise leave its own behind."""
    yield
    lucid.metal.empty_cache()


@pytest.fixture(scope="session")
def golden():
    cache: dict[str, Golden] = {}
    return lambda case: cache.setdefault(case, Golden(case))


@pytest.fixture(scope="session")
def model():
    from beers_lucid.weights import load_model

    if not (WEIGHTS / "model.safetensors.index.json").exists():
        pytest.skip("weights/Beers-base is not downloaded (make weights)")
    return load_model(
        WEIGHTS, dtype={"fp32": lucid.float32, "bf16": lucid.bfloat16}[DTYPE]
    )


_ORIGINAL_BF16 = json.loads((GOLDEN / "original_bf16_error.json").read_text())


def stack_limit(tensor: str) -> float:
    """Limit for a result that dozens of layers have been rounded into.

    In float32 it is the module tolerance.  In bfloat16 the original itself is 4% to 40% away
    from its float32 run at these points, so the port is held to being no worse than that.
    """
    return TOLERANCE if DTYPE == "fp32" else _ORIGINAL_BF16[tensor]


def relative_error(got, want: np.ndarray) -> float:
    """``||got - want|| / ||want||`` over the whole tensor."""
    got = np.asarray(
        got.to(lucid.float32).numpy() if isinstance(got, lucid.Tensor) else got,
        np.float64,
    )
    want = np.asarray(want, np.float64)
    assert got.size == want.size, (got.shape, want.shape)
    assert np.isfinite(got).all()
    return float(
        np.linalg.norm(got.reshape(-1) - want.reshape(-1)) / np.linalg.norm(want)
    )


@pytest.fixture
def close(request):
    """Assert the relative error is inside the tolerance of the precision under test."""

    def check(got, want, name: str, tolerance: float = TOLERANCE) -> None:
        err = relative_error(got, want)
        print(f"  {name:<24} {err:.2e}  (limit {tolerance:.0e})")
        assert err <= tolerance, f"{name}: relative error {err:.3e} > {tolerance:.0e}"

    return check
