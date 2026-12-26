"""The transformer block the vision tower, the decoder and the pixel head share.

All three are pre-norm blocks with rotary attention, so they are one class here,
built on lucid's: ``Block`` (the residual wiring and its names), ``RotaryAttention``
(fused QKV, QK-norm) and JiT's ``_SwiGLU`` (fused gate/up).  Checkpoints that keep
separate ``q/k/v`` or ``gate/up`` matrices are concatenated when they are loaded.
"""

from dataclasses import dataclass
from typing import override

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid import Tensor
from lucid.models._utils._text import kv_prefix, prepend_kv_prefix
from lucid.models.generative._common._transformers import RotaryAttention, timestep_embedding
from lucid.models.generative.jit._model import _SwiGLU
from lucid.models.vision._common._transformers import MLP, Block
from lucid.utils.cache import Cache

NORM_EPS = 1e-6


@dataclass(frozen=True)
class Rope:
    """Float32 rotary tables ``(rows, dim)`` and, for a batch with its own positions, the row ids.

    ``dim`` may be smaller than the head width: the remaining features are not rotated.
    """

    cos: Tensor
    sin: Tensor
    ids: Tensor | None = None  # (B, 1, L)


def rms_norm(dim: int) -> nn.RMSNorm:
    """RMSNorm with the epsilon every part of this model uses."""
    return nn.RMSNorm(dim, eps=NORM_EPS)


class GroupedRotaryAttention(RotaryAttention):
    """``RotaryAttention`` with grouped key/value heads, a free head width, a mask and a cache."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        *,
        qk_norm: bool = True,
        bias: bool = False,
    ) -> None:
        # ``attn_fp32`` here covers the rotation: a bfloat16 cosine is off by up to 0.4%.
        super().__init__(dim, num_heads, rms_norm if qk_norm else None, attn_fp32=True)
        self.num_kv_heads = num_kv_heads or num_heads
        if head_dim is not None and head_dim != self.head_dim:
            self.head_dim = head_dim
            if qk_norm:
                self.q_norm, self.k_norm = rms_norm(head_dim), rms_norm(head_dim)
        self.split = [self.num_heads, self.num_kv_heads, self.num_kv_heads]
        self.qkv = nn.Linear(dim, sum(self.split) * self.head_dim, bias=bias)
        self.proj = nn.Linear(num_heads * self.head_dim, dim, bias=bias)

    def _rotate(self, q: Tensor, k: Tensor, rope: Rope) -> tuple[Tensor, Tensor]:
        """Rotate the first ``rope`` features of each head and leave the rest as they are."""
        width, out = int(rope.cos.shape[-1]), q.dtype
        a, b = (t[..., :width].to(rope.cos.dtype) for t in (q, k))
        a, b = F.apply_rotary_emb(a, b, rope.cos, rope.sin, rope.ids)
        a, b = a.to(out), b.to(out)
        if width == self.head_dim:
            return a, b
        return lucid.cat([a, q[..., width:]], dim=-1), lucid.cat([b, k[..., width:]], dim=-1)

    @override
    def forward(
        self,
        x: Tensor,
        rope: Rope,
        mask: Tensor | None = None,
        cache: Cache | None = None,
        layer: int = 0,
        extend: bool = False,
    ) -> Tensor:
        """Attend over ``(B, L, C)``.

        ``cache`` holds rotated keys and values from before ``x``; ``extend`` appends
        this call's to it, otherwise it is a read-only prefix.
        """
        b, n = int(x.shape[0]), int(x.shape[1])
        qkv = self.qkv(x).reshape(b, n, sum(self.split), self.head_dim)
        h, g = self.num_heads, self.num_kv_heads
        q, k, v = qkv[:, :, :h], qkv[:, :, h : h + g], qkv[:, :, h + g :]
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = (t.permute(0, 2, 1, 3) for t in (q, k, v))
        q, k = self._rotate(q, k, rope)
        if cache is not None and extend:
            k, v = cache.update(k, v, layer)
        else:
            k, v = prepend_kv_prefix(k, v, kv_prefix(cache, layer))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=g != h)
        return self.proj(out.permute(0, 2, 1, 3).reshape(b, n, h * self.head_dim))


class SwiGLU(_SwiGLU):
    """JiT's fused SwiGLU without the biases."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__(dim, hidden, dropout=0.0)
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)


class TanhMLP(MLP):
    """The vision tower's feed-forward: the shared MLP with the tanh GELU."""

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class RotaryBlock(Block):
    """lucid's pre-norm ``Block`` around a rotary attention, passing its arguments through.

    The residual stream may be wider than the weights: the sub-layers work in the weights'
    dtype and their outputs are added at the stream's.  Carrying a bfloat16 model's stream
    in float32 costs two additions and keeps the rounding of dozens of layers from piling up.
    """

    def __init__(self, dim: int, attn: GroupedRotaryAttention, mlp: nn.Module, norm: type | None = None) -> None:
        nn.Module.__init__(self)  # Block's own children would only be replaced
        self.norm1 = rms_norm(dim) if norm is None else norm(dim, eps=NORM_EPS)
        self.attn = attn
        self.norm2 = rms_norm(dim) if norm is None else norm(dim, eps=NORM_EPS)
        self.mlp = mlp

    @override
    def forward(self, x: Tensor, rope: Rope, *attn_args: object, **attn_kwargs: object) -> Tensor:
        work = self.attn.proj.weight.dtype
        x = x + self.attn(self.norm1(x).to(work), rope, *attn_args, **attn_kwargs).to(x.dtype)
        return x + self.mlp(self.norm2(x).to(work)).to(x.dtype)


class TimeMLP(nn.TimestepEmbedding):
    """``nn.TimestepEmbedding`` with the exact GELU and the ``half``-spaced ladder of ADM/DiT."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__(in_dim, out_dim)
        self.act = nn.GELU()

    @override
    def _sinusoidal(self, timesteps: Tensor) -> Tensor:
        return timestep_embedding(timesteps, self.in_dim, dtype=self.linear_1.weight.dtype)
