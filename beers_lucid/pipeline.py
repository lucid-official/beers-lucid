"""The tasks: answer, generate, edit and complete images."""

import math
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import lucid
from lucid import Tensor
from lucid.models._sampling import _next_token, _SamplingParams

from beers_lucid.config import BOI, EOS_IDS, MERGE, PATCH, PIXEL_DIM
from beers_lucid.model import Canvas
from beers_lucid.processing import (
    GEN_INSTRUCTIONS,
    MASK_INSTRUCTIONS,
    Patches,
    Processor,
    Turn,
    image_to_patches,
    images_of,
    patches_to_image,
    with_instruction,
)
from beers_lucid.scheduler import FlowMatchScheduler, noise_scale
from beers_lucid.weights import load_model


class Cancelled(Exception):
    """Raised from a progress callback to stop a generation."""


@dataclass(frozen=True)
class Sampling:
    """Settings of one image; the defaults are the release's for text-to-image."""

    height: int = 32  # in 16-pixel patches, even
    width: int = 32
    steps: int = 75
    shift: float = 3.0
    cfg: float = 4.0
    image_cfg: float = 1.0
    ssg: float = 1.0
    kappa: float = 0.35
    negative: str = ""
    seed: int = 42


EDIT_DEFAULTS = {"shift": 6.0, "cfg": 6.0, "image_cfg": 1.25}

Progress = Callable[[int, int, Callable[[], Image.Image]], None]


def _on(scale: float) -> bool:
    """Guidance at a scale of one is off."""
    return not math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-6)


def swap_pixels(latents: Tensor, h: int, w: int, order: np.ndarray, ratio: float = 0.1) -> Tensor:
    """Self-swap guidance's perturbation: exchange pixel pairs of the noisy image.

    ``order`` is a permutation of the raster pixels; its first tenth trades places with the next.
    """
    n, p = h * w * PATCH * PATCH, PATCH
    pairs = min(int(n * ratio), n // 2)
    # Where each raster pixel lives once the pixels are listed patch by patch.
    home = np.arange(n).reshape(h, w, p, p).transpose(0, 2, 1, 3).reshape(-1)
    a, b = home[order[:pairs]], home[order[pairs : 2 * pairs]]
    index = np.arange(n)
    index[a], index[b] = b, a
    flat = latents.reshape(h * w, 3, p * p).permute(0, 2, 1).reshape(n, 3)
    flat = flat[lucid.tensor(index, device=latents.device.type).long()]
    return flat.reshape(h * w, p * p, 3).permute(0, 2, 1).reshape(1, h * w, PIXEL_DIM)


class BeersPipeline:
    """One checkpoint with its processor."""

    def __init__(self, folder: str | Path, *, dtype: lucid.dtype = lucid.bfloat16) -> None:
        self.processor = Processor(folder)
        self.model = load_model(folder, dtype=dtype)

    # -- text ---------------------------------------------------------------

    @staticmethod
    def user(*parts: str | Image.Image | Patches) -> Turn:
        """A user turn from text, PIL images and prepared patches."""
        return Turn("user", [image_to_patches(p) if isinstance(p, Image.Image) else p for p in parts])

    def _encode(self, image: Patches) -> Tensor:
        x = lucid.tensor(image.data[None], device=self.model.device_type)
        tokens = self.model.encode_image(x, image.h, image.w)
        lucid.eval(tokens)
        return tokens

    def tokens(
        self, turns: list[Turn], *, max_new_tokens: int = 512, do_sample: bool = True, temperature: float = 0.7,
        top_p: float = 0.8, top_k: int = 20, repetition_penalty: float = 1.0, seed: int | None = None,
        think: bool = False,
    ) -> Iterator[int]:  # fmt: skip
        """Answer a conversation token by token, ending before the end-of-turn token."""
        m, device = self.model, self.model.device_type
        if seed is not None:
            lucid.manual_seed(seed)
        images = images_of(turns)
        ids = self.processor.conversation(turns) + (self.processor.encode("<think>\n") if think else [])
        params = _SamplingParams(
            do_sample=do_sample and temperature > 0, temperature=max(temperature, 1e-5), top_k=top_k,
            top_p=top_p, dev=device, repetition_penalty=repetition_penalty, eos_token_id=EOS_IDS,
            pad_token_id=EOS_IDS[-1], cache_implementation="dynamic",
            vocab_size=m.config.text.vocab_size, pad_warning_depth=None,
        )  # fmt: skip
        with lucid.no_grad():
            hidden, cache, position = m.prefill(ids, [self._encode(i) for i in images], [i.grid for i in images])
            seen = [lucid.tensor([i], device=device).long() for i in ids] if repetition_penalty != 1.0 else []
            logits = m.text.logits(hidden[:, -1])
            for step in range(max_new_tokens):
                token = _next_token(logits.to(lucid.float32), seen, params)
                value = int(token.item())
                if value in EOS_IDS:
                    return
                yield value
                if step == max_new_tokens - 1:
                    return
                seen.append(token)
                x = m.text.embed_tokens(token.reshape(1, 1))
                rope = m.text.rope(np.full((3, 1), position))
                logits = m.text.logits(m.text.decode(x, rope, None, cache, extend=True)[:, -1])
                position += 1

    def answer(self, turns: list[Turn], **options: object) -> Iterator[str]:
        """Answer as text pieces, holding back characters that are not complete yet."""
        ids: list[int] = []
        shown = "<think>\n" if options.get("think") else ""
        if shown:
            yield shown
        text = ""
        for token in self.tokens(turns, **options):
            ids.append(token)
            full = self.processor.decode(ids, special=bool(options.get("think")))
            if full.endswith("\ufffd"):
                continue
            if len(full) > len(text):
                yield full[len(text) :]
                text = full

    # -- images -------------------------------------------------------------

    def _canvases(
        self, turns: list[Turn], s: Sampling, uncond_instruction: str
    ) -> tuple[Canvas, Canvas | None, tuple[str, ...]]:
        """Run every guidance branch's context once; returns the batch, SSG's row, and row names."""
        proc, images = self.processor, images_of(turns)
        encoded = [self._encode(i) for i in images]
        branches: list[tuple[str, list[int], bool]] = [("cond", proc.conversation(turns), True)]
        if _on(s.cfg) or (images and _on(s.image_cfg)):
            if images:
                branches.append(("image", proc.images_only(turns), True))
            if not images or _on(s.image_cfg):
                empty = proc.conversation([Turn("user", [uncond_instruction + s.negative])]) if s.negative else []
                branches.append(("uncond", empty, False))
        prefixes = []
        for _, ids, sees_images in branches:
            _, cache, position = self.model.prefill(
                [*ids, BOI], encoded if sees_images else [], [i.grid for i in images] if sees_images else []
            )
            lucid.eval(*(t for pair in cache for t in pair))
            prefixes.append((cache, position))
        canvas = self.model.make_canvas(prefixes, s.height, s.width)
        swapped = self.model.make_canvas(prefixes[:1], s.height, s.width) if _on(s.ssg) else None
        return canvas, swapped, tuple(b[0] for b in branches)

    @staticmethod
    def _guide(x0: Tensor, names: tuple[str, ...], s: Sampling) -> Tensor:
        """Combine the branches' predictions."""
        rows = {n: x0[i : i + 1] for i, n in enumerate(names)}
        cond = rows["cond"]
        if "image" in rows:
            out = rows["image"] + s.cfg * (cond - rows["image"]) if "uncond" not in rows else (
                rows["uncond"]
                + s.image_cfg * (rows["image"] - rows["uncond"])
                + s.cfg * (cond - rows["image"])
            )
            return out
        if "uncond" in rows:
            return rows["uncond"] + s.cfg * (cond - rows["uncond"])
        return cond

    def denoise(
        self, turns: list[Turn], s: Sampling, *, uncond_instruction: str = "", noise: Tensor | None = None,
        swaps: list[np.ndarray] | None = None, progress: Progress | None = None,
    ) -> np.ndarray:  # fmt: skip
        """Sample one image as raster patches; ``noise`` and ``swaps`` replace the random draws."""
        h, w = s.height, s.width
        if h % MERGE or w % MERGE or h < MERGE or w < MERGE:
            raise ValueError(f"height and width are 16-pixel units and must be even, got {h}x{w}")
        rng = np.random.default_rng(s.seed)
        with lucid.no_grad():
            canvas, swapped, names = self._canvases(turns, s, uncond_instruction)
            if noise is None:
                lucid.manual_seed(s.seed)
                noise = lucid.randn(1, h * w, PIXEL_DIM, device=self.model.device_type) * noise_scale(h, w)
            x = noise
            scheduler = FlowMatchScheduler(s.steps, s.shift, s.kappa)
            for i in range(s.steps):
                t = lucid.tensor([scheduler.sigmas[i] * 1000.0], device=self.model.device_type)
                pred = self.model(x, t, canvas).sample
                x0 = self._guide(pred, names, s)
                if swapped is not None:
                    order = swaps[i] if swaps is not None else rng.permutation(h * w * PATCH * PATCH)
                    other = self.model(swap_pixels(x, h, w, order), t, swapped).sample
                    x0 = x0 + (s.ssg - 1.0) * (pred[:1] - other)
                x = scheduler.step(x0, i, x)
                lucid.eval(x)
                if progress is not None:
                    shown = x0
                    progress(i + 1, s.steps, lambda: patches_to_image(shown[0].numpy(), h, w))
            return x[0].numpy()

    def _image(self, turns: list[Turn], s: Sampling, **kw: object) -> Image.Image:
        return patches_to_image(self.denoise(turns, s, **kw), s.height, s.width)

    def generate(
        self, prompt: str, s: Sampling = Sampling(), *, instruction: str | None = None, **kw: object
    ) -> Image.Image:
        """Text to image.  The training instruction is drawn from the seed unless given."""
        if instruction is None:
            instruction = random.Random(s.seed).choice(GEN_INSTRUCTIONS)
        return self._image([self.user(instruction + prompt)], s, uncond_instruction=instruction, **kw)

    def edit(
        self, turns: list[Turn], s: Sampling = Sampling(**EDIT_DEFAULTS), *, instruction: str | None = None,
        **kw: object,
    ) -> Image.Image:  # fmt: skip
        """Next image of a conversation with images.

        A single turn is the release's ``edit_image`` (no instruction in front of the text);
        with history it is ``chat(force_image=True)``, which prepends one drawn from the seed.
        """
        drawn = random.Random(s.seed).choice(GEN_INSTRUCTIONS)
        if len(turns) > 1:
            turns = with_instruction(turns, drawn if instruction is None else instruction)
        return self._image(turns, s, uncond_instruction=drawn, **kw)

    def complete(
        self, masked: Patches, caption: str, s: Sampling, *, instruction: str | None = None, **kw: object
    ) -> Image.Image:
        """Fill in a masked reference image (see :mod:`beers_lucid.masking`)."""
        rng = random.Random(s.seed)
        chosen = rng.choice(MASK_INSTRUCTIONS) if instruction is None else instruction
        return self._image(
            [self.user(masked, chosen + caption)], s, uncond_instruction=rng.choice(GEN_INSTRUCTIONS), **kw
        )
