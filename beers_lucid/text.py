"""The Qwen3-VL language model with lucid's causal generation."""

from typing import ClassVar, override

import numpy as np

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid import Tensor
from lucid.models import CausalLMOutput, PretrainedModel
from lucid.models._mixins import CausalLMMixin
from lucid.models._utils._text import embed_tokens
from lucid.utils.cache import Cache

from beers_lucid.config import BeersTextConfig
from beers_lucid.layers import GroupedRotaryAttention, Rope, RotaryBlock, SwiGLU, rms_norm
from beers_lucid.positions import text_rope


class BeersTextModel(PretrainedModel, CausalLMMixin):
    """Decoder blocks, final norm and the tied output head.

    ``generate`` (from the mixin) serves plain text.  Sequences with images are run through
    :meth:`decode` with their own positions and mask.
    """

    config_class: ClassVar[type[BeersTextConfig]] = BeersTextConfig
    _input_embeddings: ClassVar[str] = "embed_tokens"

    def __init__(self, config: BeersTextConfig) -> None:
        super().__init__(config)
        self.config: BeersTextConfig = config
        d = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, d)
        self.layers = nn.ModuleList(
            [
                RotaryBlock(
                    d,
                    GroupedRotaryAttention(
                        d, config.num_attention_heads, config.num_key_value_heads, config.head_dim
                    ),
                    SwiGLU(d, config.intermediate_size),
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = rms_norm(d)

    def rope(self, *position_ids: np.ndarray) -> Rope:
        """Rotary tables for one ``(3, L)`` array of ids per batch row."""
        c, device = self.config, self.embed_tokens.weight.device.type
        return text_rope(list(position_ids), c.head_dim, c.rope_theta, c.mrope_section, device)

    def decode(
        self, x: Tensor, rope: Rope, mask: Tensor | None = None, cache: Cache | None = None, extend: bool = False
    ) -> Tensor:
        """``(B, L, D)`` embeddings to final hidden states, float32."""
        x = x.to(lucid.float32)
        for i, layer in enumerate(self.layers):
            x = layer(x, rope, mask, cache, i, extend)
        return self.norm(x)

    def logits(self, hidden: Tensor) -> Tensor:
        """Score the vocabulary with the tied embedding table."""
        table = self.embed_tokens.weight
        return F.linear(hidden.to(table.dtype), table)

    @override
    def forward(
        self,
        input_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool = False,
    ) -> CausalLMOutput:
        """Plain causal text, positions counted from the cache's length."""
        x = embed_tokens(self.embed_tokens, input_ids, inputs_embeds)
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        n = int(x.shape[1])
        rope = self.rope(np.broadcast_to(np.arange(past, past + n), (3, n)))
        mask = None
        if n > 1:
            keep = np.tril(np.ones((n, past + n), dtype=bool), past)
            mask = lucid.tensor(keep, device=x.device.type)
        hidden = self.decode(x, rope, mask, past_key_values, extend=past_key_values is not None)
        return CausalLMOutput(logits=self.logits(hidden), past_key_values=past_key_values)
