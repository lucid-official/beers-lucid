"""The name mapping and the loader's refusal of checkpoints that do not fit (no model)."""

import json

import pytest

from beers_lucid import weights
from tests.conftest import WEIGHTS

needs_index = pytest.mark.skipif(
    not (WEIGHTS / "model.safetensors.index.json").exists(),
    reason="weights are not downloaded",
)


@needs_index
def test_every_tensor_has_one_place():
    names = [n for n, _ in weights.checkpoint_tensors(WEIGHTS)]
    places = [p for n in names if (p := weights.translate(n)) is not None]
    assert len(names) == 853
    assert len(set(places)) == len(places)
    assert all("deepstack" in n for n in names if weights.translate(n) is None)


def test_unknown_name_is_an_error():
    with pytest.raises(KeyError):
        weights.translate("model.language_model.layers.0.self_attn.r_proj.weight")


@needs_index
@pytest.mark.parametrize("change", ["missing", "extra"])
def test_wrong_checkpoint_is_an_error(tmp_path, change):
    index = json.loads((WEIGHTS / "model.safetensors.index.json").read_text())
    table = index["weight_map"]
    if change == "missing":
        del table["model.language_model.layers.3.self_attn.o_proj.weight"]
    else:
        table["model.language_model.layers.36.self_attn.o_proj.weight"] = next(
            iter(table.values())
        )
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "config.json").write_text((WEIGHTS / "config.json").read_text())
    with pytest.raises(
        RuntimeError, match=change if change == "missing" else "unexpected"
    ):
        weights.load_model(tmp_path)
