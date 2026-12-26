"""The pixel prediction head: low head, HiGate, high head and refinement."""

from typing import override

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid import Tensor

from beers_lucid.config import MERGE, PIXEL_DIM, BeersConfig
from beers_lucid.layers import (
    GroupedRotaryAttention,
    RotaryBlock,
    SwiGLU,
    TimeMLP,
    rms_norm,
)
from beers_lucid.positions import head_rope


class PixelTransformer(nn.Module):
    """Bidirectional blocks over an image grid, with an optional unrotated time token in front."""

    def __init__(
        self,
        dim: int,
        heads: int,
        kv_heads: int,
        depth: int,
        time_dim: int | None,
        out: int | None,
    ) -> None:
        super().__init__()
        self.head_dim = dim // heads
        self.time_proj = nn.Linear(time_dim, dim) if time_dim is not None else None
        self.blocks = nn.ModuleList(
            [
                RotaryBlock(
                    dim,
                    GroupedRotaryAttention(dim, heads, kv_heads),
                    SwiGLU(dim, 4 * dim),
                )
                for _ in range(depth)
            ]
        )
        self.norm = rms_norm(dim) if out is not None else None
        self.linear = nn.Linear(dim, out) if out is not None else None

    @override
    def forward(self, x: Tensor, h: int, w: int, time: Tensor | None = None) -> Tensor:
        """``(B, h * w, dim)`` tokens and a ``(B, time_dim)`` embedding; returns float32."""
        x, context = x.to(lucid.float32), 0
        if self.time_proj is not None:
            assert time is not None
            token = self.time_proj(time).to(x.dtype).unsqueeze(1)
            x, context = lucid.cat([token, x], dim=1), 1
        rope = head_rope(h, w, self.head_dim, context, x.device.type)
        for block in self.blocks:
            x = block(x, rope)
        x = x[:, context:]
        if self.norm is not None and self.linear is not None:
            x = self.linear(self.norm(x).to(self.linear.weight.dtype))
        return x.to(lucid.float32)


class HiGate(nn.Module):
    """Add a gated 64-dimensional reading of the raw patch embedding to the low head's output."""

    def __init__(self, dim: int, bottleneck: int) -> None:
        super().__init__()
        self.gate_fc1 = nn.Linear(dim, dim)
        self.gate_fc2 = nn.Linear(dim, 1)
        self.patch_norm = nn.LayerNorm(dim)
        self.adapter_fc1 = nn.Linear(dim, bottleneck)
        self.adapter_fc2 = nn.Linear(bottleneck, dim)
        self.info_norm = nn.LayerNorm(dim)
        self.out_norm = nn.LayerNorm(dim)

    def gate(self, low: Tensor) -> Tensor:
        """One unbounded scalar per patch."""
        return self.gate_fc2(F.silu(self.gate_fc1(low)))

    def info(self, patches: Tensor) -> Tensor:
        """The patch embedding through the bottleneck."""
        return self.adapter_fc2(F.silu(self.adapter_fc1(self.patch_norm(patches))))

    @override
    def forward(self, low: Tensor, patches: Tensor) -> Tensor:
        return self.out_norm(low + self.gate(low) * self.info_norm(self.info(patches)))


class PixelHead(nn.Module):
    """Decoder states of the canvas to a clean-image prediction, patch by patch."""

    def __init__(self, config: BeersConfig) -> None:
        super().__init__()
        t, d = config.text, config.high_dim
        self.dim = d
        self.low_time = TimeMLP(config.time_dim, config.time_dim)
        self.high_time = TimeMLP(config.time_dim, config.time_dim)
        self.low = PixelTransformer(
            t.hidden_size, t.num_attention_heads, t.num_key_value_heads,
            config.low_num_layers, config.time_dim, MERGE**2 * d,
        )  # fmt: skip
        self.gate = HiGate(d, config.gate_bottleneck)
        heads = config.high_num_heads
        self.high = PixelTransformer(
            d, heads, heads, config.high_num_layers, config.time_dim, PIXEL_DIM
        )
        self.post = PixelTransformer(
            PIXEL_DIM, heads, heads, config.post_num_layers, None, None
        )

    def split(self, low: Tensor, h: int, w: int) -> Tensor:
        """One merged token to its four patches, in raster order."""
        b, p = int(low.shape[0]), MERGE
        x = low.reshape(b, h // p, w // p, self.dim, p, p).permute(0, 1, 4, 2, 5, 3)
        return x.reshape(b, h * w, self.dim)

    @override
    def forward(
        self, hidden: Tensor, patches: Tensor, t: Tensor, h: int, w: int
    ) -> Tensor:
        """``hidden (B, hw/4, D)``, ``patches (B, hw, 1024)``, ``t (B,)`` to ``(B, hw, 768)`` float32."""
        low = self.split(
            self.low(hidden, h // MERGE, w // MERGE, self.low_time(t)), h, w
        )
        x = self.high(self.gate(low, patches), h, w, self.high_time(t))
        return self.post(x, h, w)
