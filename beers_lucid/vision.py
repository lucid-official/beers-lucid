"""The Qwen3-VL vision tower, shared by clean images and the noisy canvas."""

from functools import lru_cache
from typing import ClassVar, override

import numpy as np

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid import Tensor
from lucid.models import PretrainedModel

from beers_lucid.config import MERGE, PATCH, PIXEL_DIM, BeersVisionConfig
from beers_lucid.layers import GroupedRotaryAttention, RotaryBlock, TanhMLP
from beers_lucid.positions import merge_order, vision_rope


@lru_cache(maxsize=32)
def _interpolation(h: int, w: int, side: int, device: str) -> tuple[Tensor, Tensor]:
    """Rows and weights of the bilinear position lookup, ``(4, h * w)`` each, raster order."""

    def axis(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        at = (
            np.linspace(0, side - 1, n, dtype=np.float32)
            if n > 1
            else np.zeros(1, np.float32)
        )
        low = at.astype(np.int64)
        return low, np.minimum(low + 1, side - 1), at - low

    (r0, r1, dr), (c0, c1, dc) = axis(h), axis(w)
    rows, weights = [], []
    for r, wr in ((r0, 1 - dr), (r1, dr)):
        for c, wc in ((c0, 1 - dc), (c1, dc)):
            rows.append((r[:, None] * side + c[None]).reshape(-1))
            weights.append((wr[:, None] * wc[None]).reshape(-1))
    return (
        lucid.tensor(np.stack(rows), device=device).long(),
        lucid.tensor(np.stack(weights).astype(np.float32), device=device),
    )


class PatchMerger(nn.Module):
    """Four patches to one language-model token."""

    def __init__(self, dim: int, out: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim * MERGE**2, dim * MERGE**2)
        self.fc2 = nn.Linear(dim * MERGE**2, out)

    @override
    def forward(self, x: Tensor) -> Tensor:
        b, n, c = (int(s) for s in x.shape)
        x = (
            self.norm(x)
            .to(self.fc1.weight.dtype)
            .reshape(b, n // MERGE**2, c * MERGE**2)
        )
        return self.fc2(F.gelu(self.fc1(x)))


class BeersVisionModel(PretrainedModel):
    """Patches in raster order to merged tokens, plus the raw patch embedding HiGate reads.

    The patch projection stays float32 whatever the weights are, as in the release
    (``_ensure_fast_patch_embed``); its convolution covers each patch exactly once, so it
    is a linear layer over the flattened patch.
    """

    config_class: ClassVar[type[BeersVisionConfig]] = BeersVisionConfig

    def __init__(self, config: BeersVisionConfig) -> None:
        super().__init__(config)
        self.config: BeersVisionConfig = config
        d, heads = config.hidden_size, config.num_heads
        self.head_dim = d // heads
        self.side = int(config.num_position_embeddings**0.5)
        self.patch_embed = nn.Linear(config.temporal_patch_size * PIXEL_DIM, d)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, d)
        self.blocks = nn.ModuleList(
            [
                RotaryBlock(
                    d,
                    GroupedRotaryAttention(d, heads, qk_norm=False, bias=True),
                    TanhMLP(d, config.intermediate_size),
                    nn.LayerNorm,
                )
                for _ in range(config.depth)
            ]
        )
        self.merger = PatchMerger(d, config.out_hidden_size)

    def embed(self, patches: Tensor) -> Tensor:
        """``(B, N, 768)`` raster RGB patches to ``(B, N, D)``: a still image repeated in time."""
        b, n = int(patches.shape[0]), int(patches.shape[1])
        frames = self.config.temporal_patch_size
        x = patches.to(lucid.float32).reshape(b, n, 3, 1, PATCH * PATCH)
        x = x.expand(b, n, 3, frames, PATCH * PATCH).reshape(b, n, frames * PIXEL_DIM)
        return self.patch_embed(x)

    def encode(self, embedded: Tensor, h: int, w: int) -> Tensor:
        """Run the blocks over embedded raster patches; returns ``(B, N / 4, out)``."""
        device = embedded.device.type
        rows, weights = _interpolation(h, w, self.side, device)
        table = self.pos_embed.weight
        pos = (table[rows].to(lucid.float32) * weights.unsqueeze(-1)).sum(dim=0)
        order = lucid.tensor(merge_order(h, w), device=device).long()
        x = (embedded + pos.unsqueeze(0))[:, order]
        rope = vision_rope(h, w, self.head_dim, device)
        for block in self.blocks:
            x = block(x, rope)
        return self.merger(x)

    @override
    def forward(self, patches: Tensor, h: int, w: int) -> tuple[Tensor, Tensor]:
        """``(merged tokens, patch embedding in raster order)``."""
        embedded = self.embed(patches)
        return self.encode(embedded, h, w), embedded
