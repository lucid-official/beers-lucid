"""Every module against the original, each fed the original's own input."""

import lucid
import pytest

from beers_lucid.config import MERGE
from beers_lucid.positions import merge_order
from tests.conftest import stack_limit

CASES = [("t2i", 16, 16), ("t2i_wide", 12, 20), ("edit", 12, 16)]


@pytest.fixture(autouse=True)
def _no_grad():
    with lucid.no_grad():
        yield


def raster(golden_patch, h, w):
    """The original keeps patch embeddings in merge order; ours are raster."""
    import numpy as np

    out = np.empty_like(golden_patch)
    out[merge_order(h, w)] = golden_patch
    return out


@pytest.mark.parametrize("case,h,w", CASES)
def test_vision_tower(model, golden, close, case, h, w):
    g = golden(case)
    merged, patches = model.vision(g.tensor("noise").unsqueeze(0), h, w)
    close(patches, raster(g["vit.patch"], h, w), "patch embedding")
    close(merged, g["vit.merged"], "merged tokens")


def test_vision_blocks(model, golden, close):
    g, (h, w) = golden("t2i"), (16, 16)
    from beers_lucid.positions import vision_rope

    rope = vision_rope(h, w, model.vision.head_dim, "metal")
    x = g.tensor("vit.block0.in").unsqueeze(0)
    close(model.vision.blocks[0](x, rope), g["vit.block0"], "block 0")
    last = g.tensor("vit.block_last").unsqueeze(0)
    close(model.vision.merger(last), g["vit.merged"], "merger")


def test_understanding_image(model, golden, close):
    """Pixel values of the reference's processor, through the clean-image path."""
    g = golden("understand")
    _, h, w = (int(v) for v in g["grid"][0])
    px = raster(g["pixel_values"], h, w).reshape(h * w, 3, 2, 256)
    x = lucid.tensor(px[:, :, 0].reshape(1, h * w, 768), device="metal")
    close(model.encode_image(x, h, w), g["vit.merged"], "merged tokens")


@pytest.mark.parametrize("case", ["t2i", "t2i_wide", "edit"])
def test_decoder(model, golden, close, case):
    """Layer 0 alone, then the whole stack, from the original's embeddings.

    The two tokens after the canvas (EOI, EOS) are left out: nothing before them can see
    them and nothing reads them, so the port does not run them at all.  The original masks
    the canvas from them when editing, which is the only place its rows differ.
    """
    from beers_lucid.positions import causal_image_mask

    g, n = golden(case), -2
    ids, positions = g.ids("call0.input_ids"), g["call0.position_ids"][:, 0]
    rope = model.text.rope(positions)
    mask = lucid.tensor(causal_image_mask(ids), device="metal")
    x = g.tensor("llm.layer0.in")
    layer = model.text.layers[0]
    close(
        layer.attn(layer.norm1(x).to(model.dtype), rope, mask)[:, :n],
        g["llm.layer0.attn"][:, :n],
        "layer 0 attention",
    )
    close(layer(x, rope, mask)[:, :n], g["llm.layer1.in"][:, :n], "layer 0")
    close(
        model.text.decode(x, rope, mask)[:, :n],
        g["llm.final"][:, :n],
        "36 layers + norm",
        stack_limit(f"{case}/llm.final"),
    )


def test_every_decoder_layer(model, golden, close):
    """Each of the 36 layers from the original's input to it."""
    from beers_lucid.positions import causal_image_mask

    g = golden("layers")
    ids, depth = g.ids("call0.input_ids"), len(model.text.layers)
    rope = model.text.rope(g["call0.position_ids"][:, 0])
    mask = lucid.tensor(causal_image_mask(ids), device="metal")
    for i, layer in enumerate(model.text.layers):
        out = layer(g.tensor(f"llm.layer{i}.in"), rope, mask)
        name = f"llm.layer{i + 1}.in"
        if i == depth - 1:
            out, name = model.text.norm(out), "llm.final"
        close(out[:, :-2], g[name][:, :-2], f"layer {i}")


def test_time_embeddings(model, golden, close):
    g = golden("t2i")
    t = lucid.tensor([float(g["sigmas"][0]) * 1000.0], device="metal")
    close(model.time_token(t), g["time_token"], "time token")


@pytest.mark.parametrize("case,h,w", CASES)
def test_pixel_head(model, golden, close, case, h, w):
    g, head = golden(case), model.head
    t = lucid.tensor([float(g["sigmas"][0]) * 1000.0], device="metal")
    hidden = g.tensor("head.low_in").unsqueeze(0)
    patches = lucid.tensor(raster(g["vit.patch"], h, w), device="metal").unsqueeze(0)
    low = head.low(hidden, h // MERGE, w // MERGE, head.low_time(t))
    close(low, g["head.low"], "low head")
    low = head.split(g.tensor("head.low").unsqueeze(0), h, w)
    close(head.gate.gate(low), g["head.gate"], "HiGate gate")
    close(head.gate.info(patches), g["head.hi_info"], "HiGate info")
    close(head.gate(low, patches), g["head.gated"], "HiGate output")
    gated = g.tensor("head.gated").unsqueeze(0)
    close(head.high(gated, h, w, head.high_time(t)), g["head.high"], "high head")
    high = g.tensor("head.high").unsqueeze(0)
    close(head.post(high, h, w), g["head.post"], "refinement")
    close(head(hidden, patches, t, h, w), g["head.post"], "whole head")
