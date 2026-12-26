"""Inputs, sampler and whole tasks against the original's recordings."""

import numpy as np
import pytest
from PIL import Image

import lucid
from beers_lucid import BeersPipeline, Processor, Sampling, Turn, image_to_patches
from beers_lucid.config import BOI, EOI, IM_END, IMG_PAD, TIME
from beers_lucid.positions import merge_order, mrope_ids
from beers_lucid.scheduler import FlowMatchScheduler
from tests.conftest import ROOT, WEIGHTS, stack_limit

SCENES = [ROOT / "tests" / "assets" / f"scene{i}.png" for i in (0, 1)]
INSTRUCTION = "Generate an image based on the following description: "


@pytest.fixture(scope="session")
def pipe(model):
    p = BeersPipeline.__new__(BeersPipeline)
    p.model, p.processor = model, Processor(WEIGHTS)
    return p


def canvas_block(h, w):
    return [BOI, TIME, *[IMG_PAD] * (h * w // 4), EOI, IM_END]


def sampling(kw) -> Sampling:
    names = {"num_steps": "steps", "cfg_scale": "cfg", "image_cfg_scale": "image_cfg", "ssg_scale": "ssg",
             "negative_prompt": "negative"}  # fmt: skip
    return Sampling(**{names.get(k, k): v for k, v in kw.items() if k != "instruction_prompt"})


# -- inputs (no model) ------------------------------------------------------


def test_image_processor(golden):
    g = golden("understand")
    p = image_to_patches(Image.open(SCENES[0]))
    assert [1, p.h, p.w] == g["grid"][0].tolist()
    want = g["pixel_values"].reshape(p.h * p.w, 3, 2, 256)
    got = p.data[merge_order(p.h, p.w)].reshape(p.h * p.w, 3, 256)
    np.testing.assert_allclose(got, want[:, :, 0], atol=1e-6)
    np.testing.assert_allclose(got, want[:, :, 1], atol=1e-6)


def test_text_to_image_ids(golden):
    g = golden("t2i_wide")
    proc, h, w = Processor(WEIGHTS), 12, 20
    for call, text in ((0, g.meta["prompt"]), (1, "blurry, low quality")):
        ids = proc.conversation([Turn("user", [INSTRUCTION + text])]) + canvas_block(h, w)
        assert ids == g.ids(f"call{call}.input_ids")
        np.testing.assert_array_equal(mrope_ids(ids, [(h, w)]), g[f"call{call}.position_ids"][:, 0])


def test_unconditional_ids(golden):
    assert canvas_block(16, 16) == golden("t2i").ids("call1.input_ids")


def test_edit_ids(golden):
    g, proc = golden("edit"), Processor(WEIGHTS)
    image = image_to_patches(Image.open(SCENES[0]))
    turns = [Turn("user", [image, g.meta["text"]])]
    for call, ids in ((0, proc.conversation(turns)), (1, proc.images_only(turns))):
        ids = ids + canvas_block(12, 16)
        assert ids == g.ids(f"call{call}.input_ids")
        np.testing.assert_array_equal(
            mrope_ids(ids, [image.grid, (12, 16)]), g[f"call{call}.position_ids"][:, 0]
        )


def test_scheduler(golden, close):
    g = golden("t2i")
    s = FlowMatchScheduler(4, 3.0, 0.35)
    np.testing.assert_array_equal(np.float32(s.sigmas[:-1]), np.float32(g["sigmas"]))
    x = g.tensor("noise")
    for i in range(4):
        x = s.step(g.tensor(f"step{i}.x0"), i, x)
        close(x, g[f"step{i}.latents"], f"latents after step {i}", 1e-5)


# -- whole tasks -------------------------------------------------------------


def chat_turns(g):
    a, b = (image_to_patches(Image.open(p)) for p in SCENES)
    first, second = g.meta["texts"]
    return [Turn("user", [a, first]), Turn("assistant", [b]), Turn("user", [second])]


def run(pipe, g, turns, steps, **kw):
    """Follow the original step by step from its own noise; returns the final patches."""
    s = sampling(g.meta["kw"])
    assert s.steps == steps
    return pipe.denoise(turns, s, noise=g.tensor("noise").unsqueeze(0), **kw)


@pytest.mark.parametrize("case,steps", [("t2i", 4), ("t2i_wide", 1), ("edit", 2), ("chat", 2)])
def test_sampling(pipe, golden, close, case, steps):
    """Every guidance branch and step of a task, from the original's noise to its last latents."""
    from beers_lucid.processing import with_instruction

    g, extra = golden(case), {}
    if case.startswith("t2i"):
        turns = [Turn("user", [INSTRUCTION + g.meta["prompt"]])]
        extra["uncond_instruction"] = INSTRUCTION
        if case == "t2i_wide":
            extra["swaps"] = [g["ssg_perm2"]]
    elif case == "edit":
        turns = [Turn("user", [image_to_patches(Image.open(SCENES[0])), g.meta["text"]])]
    else:
        import random

        from beers_lucid.processing import GEN_INSTRUCTIONS

        turns = with_instruction(chat_turns(g), random.Random(3).choice(GEN_INSTRUCTIONS))
        ids = pipe.processor.conversation(turns) + canvas_block(12, 12)
        assert ids == g.ids("chat.input_ids")
    got = run(pipe, g, turns, steps, **extra)
    last = f"step{steps - 1}.latents"
    close(got, g[last], f"{case} final image", stack_limit(f"{case}/{last}"))


def test_understanding(pipe, golden, close):
    g = golden("understand")
    turns = [pipe.user(Image.open(SCENES[0]), g.meta["question"])]
    ids = pipe.processor.conversation(turns)
    assert ids == g.ids("input_ids")
    np.testing.assert_array_equal(mrope_ids(ids, [turns[0].content[0].grid]), g["position_ids"][:, 0])
    image = turns[0].content[0]
    with lucid.no_grad():
        hidden, _, _ = pipe.model.prefill(ids, [pipe._encode(image)], [image.grid])
        close(pipe.model.text.logits(hidden[:, -1]), g["logits"][0], "first logits")
    assert list(pipe.tokens(turns, max_new_tokens=32, do_sample=False)) == g.ids("greedy")
    assert "".join(pipe.answer(turns, max_new_tokens=32, do_sample=False)) == g.meta["answer"]


def test_plain_text_generation(pipe, golden):
    """``generate`` inherited from lucid's CausalLMMixin (the original's ``generate_text``)."""
    g = golden("text")
    ids = pipe.processor.encode(g.meta["prompt"]) + [IM_END]
    out = pipe.model.text.generate(lucid.tensor([ids], device="metal").long(), max_new_tokens=12)
    text = pipe.processor.decode([int(i) for i in out[0].tolist()[len(ids) :]])
    assert text == g.meta["answer"]
