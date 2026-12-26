"""Decoder, vision tower and pixel head as one model, and its denoising step."""

from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np

import lucid
from lucid import Tensor
from lucid.models import DiffusionModelOutput, ImageGenerationModel, PretrainedModel
from lucid.utils.cache import DynamicCache

from beers_lucid.config import IMG_PAD, MERGE, TIME, BeersConfig
from beers_lucid.head import PixelHead
from beers_lucid.layers import Rope, TimeMLP
from beers_lucid.positions import causal_image_mask, image_runs, mrope_ids
from beers_lucid.text import BeersTextModel
from beers_lucid.vision import BeersVisionModel


@dataclass
class Prefix:
    """Everything before the canvas, already run through the decoder.

    The decoder is causal up to the canvas, so these keys and values are the same at every
    denoising step.  Rows are padded on the left to one length; ``keep`` marks real slots.
    """

    cache: DynamicCache
    keep: np.ndarray  # (B, P) bool
    starts: list[int]  # position id of each row's time token

    @property
    def rows(self) -> int:
        return len(self.starts)


@dataclass
class Canvas:
    """What the decoder needs for the ``[TIME, image...]`` block, constant across steps."""

    prefix: Prefix
    rope: Rope
    mask: Tensor
    h: int
    w: int


class BeersForConditionalGeneration(ImageGenerationModel):
    """Understanding and pixel-space generation in one decoder."""

    config_class: ClassVar[type[BeersConfig]] = BeersConfig

    def __init__(self, config: BeersConfig) -> None:
        PretrainedModel.__init__(self, config)
        self.config: BeersConfig = config
        self.text = BeersTextModel(config.text)
        self.vision = BeersVisionModel(config.vision)
        self.time_token = TimeMLP(config.time_token_freq_dim, config.text.hidden_size)
        self.head = PixelHead(config)

    @property
    def device_type(self) -> str:
        return self.text.embed_tokens.weight.device.type

    @property
    def dtype(self) -> lucid.dtype:
        return self.text.embed_tokens.weight.dtype

    def encode_image(self, patches: Tensor, h: int, w: int) -> Tensor:
        """A clean image's ``(1, hw/4, D)`` tokens."""
        return self.vision(patches, h, w)[0]

    def embed_sequence(self, ids: list[int], images: list[Tensor]) -> Tensor:
        """Token embeddings with every time slot at ``t = 0`` and every image block filled in."""
        x = self.text.embed_tokens(lucid.tensor([ids], device=self.device_type).long())
        runs = image_runs(ids)
        if len(runs) != len(images):
            raise ValueError(
                f"{len(runs)} image blocks but {len(images)} encoded images"
            )
        if not runs:
            return x
        clean = (
            self.time_token(lucid.zeros(1, device=self.device_type))
            .unsqueeze(0)
            .to(x.dtype)
        )
        parts, at = [], 0
        for (start, end), image in zip(runs, images, strict=True):
            if ids[start - 1] != TIME:
                raise ValueError("an image block must follow a time token")
            parts += [x[:, at : start - 1], clean, image.to(x.dtype)]
            at = end
        return lucid.cat([*parts, x[:, at:]], dim=1)

    def prefill(
        self, ids: list[int], images: list[Tensor], grids: list[tuple[int, int]]
    ) -> tuple[Tensor, DynamicCache, int]:
        """Run a sequence of text and clean images; returns hidden states, cache, next position."""
        positions = mrope_ids(ids, grids)
        mask = lucid.tensor(causal_image_mask(ids), device=self.device_type)
        cache = DynamicCache()
        hidden = self.text.decode(
            self.embed_sequence(ids, images),
            self.text.rope(positions),
            mask,
            cache,
            extend=True,
        )
        return hidden, cache, int(positions[0, -1]) + 1

    def make_canvas(
        self, prefixes: list[tuple[DynamicCache, int]], h: int, w: int, bucket: int = 1
    ) -> Canvas:
        """Stack prefixes ``(cache, next position)`` into one batch in front of an ``h x w`` canvas."""
        if h % MERGE or w % MERGE:
            raise ValueError(f"the grid {h}x{w} must be even")
        lengths = [c.get_seq_length() for c, _ in prefixes]
        width = -(-max(lengths) // bucket) * bucket
        keep = np.zeros((len(prefixes), width), dtype=bool)
        for row, n in zip(keep, lengths, strict=True):
            row[width - n :] = True
        joined = DynamicCache()
        for i in range(self.config.text.num_hidden_layers):
            sides = []
            for side in (0, 1):
                rows = []
                for (cache, _), n in zip(prefixes, lengths, strict=True):
                    t = cache[i][side]
                    if n < width:
                        b, g, _, d = (int(s) for s in t.shape)
                        pad = lucid.zeros(
                            (b, g, width - n, d), dtype=t.dtype, device=t.device.type
                        )
                        t = lucid.cat([pad, t], dim=2)
                    rows.append(t)
                sides.append(lucid.cat(rows, dim=0) if len(rows) > 1 else rows[0])
            joined.update(sides[0], sides[1], i)
        prefix = Prefix(joined, keep, [p for _, p in prefixes])

        n = h * w // MERGE**2
        block = mrope_ids([TIME] + [IMG_PAD] * n, [(h, w)])
        rope = self.text.rope(*(block + p for p in prefix.starts))
        # The time token precedes the image and must not see it; the image sees everything.
        own = np.ones((1 + n, 1 + n), dtype=bool)
        own[0, 1:] = False
        mask = np.concatenate(
            [
                np.broadcast_to(keep[:, None], (len(keep), 1 + n, width)),
                np.broadcast_to(own[None], (len(keep), 1 + n, 1 + n)),
            ],
            axis=2,
        )[:, None]
        return Canvas(prefix, rope, lucid.tensor(mask, device=self.device_type), h, w)

    def canvas_hidden(self, merged: Tensor, t: Tensor, canvas: Canvas) -> Tensor:
        """Decoder states of the image tokens, one row per prefix."""
        rows = canvas.prefix.rows
        time = self.time_token(t).to(merged.dtype).reshape(1, 1, -1)
        x = lucid.cat([time, merged], dim=1)
        x = x.expand(rows, *x.shape[1:])
        return self.text.decode(x, canvas.rope, canvas.mask, canvas.prefix.cache)[:, 1:]

    @override
    def forward(
        self, sample: Tensor, timestep: Tensor, canvas: Canvas
    ) -> DiffusionModelOutput:
        """Predict the clean image under every prefix of ``canvas``.

        ``sample`` is ``(1, hw, 768)`` raster patches in float32 and ``timestep`` ``(1,)`` in
        ``[0, 1000]``; the prediction is ``(rows, hw, 768)`` float32.  The branches share the
        noisy image, so the vision tower runs once.
        """
        rows, h, w = canvas.prefix.rows, canvas.h, canvas.w
        merged, patches = self.vision(sample, h, w)
        hidden = self.canvas_hidden(merged, timestep, canvas)
        patches = patches.expand(rows, *patches.shape[1:])
        return DiffusionModelOutput(
            sample=self.head(hidden, patches, timestep.expand(rows), h, w)
        )
