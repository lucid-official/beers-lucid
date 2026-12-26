"""Choosing the next token, in the release's order of operations (``_select_next_token``)."""

from dataclasses import dataclass

import lucid
import lucid.nn.functional as F
from lucid import Tensor


@dataclass(frozen=True)
class TokenSampler:
    """The release's text sampling; its defaults, too."""

    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    repetition_penalty: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must not be negative")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")

    def __call__(self, logits: Tensor, seen: list[int]) -> int:
        """Pick from ``(V,)`` logits; ``seen`` is every id so far, the prompt included."""
        if not self.do_sample or self.temperature <= 0:
            return int(lucid.argmax(logits, dim=-1).item())
        scores = logits.to(lucid.float32)
        if self.repetition_penalty != 1.0 and seen:
            ids = lucid.tensor(sorted(set(seen)), device=scores.device.type).long()
            repeated = lucid.zeros_like(scores).scatter(
                0, ids, lucid.ones(len(ids), device=scores.device.type)
            )
            p = self.repetition_penalty
            penalised = lucid.where(scores < 0, scores * p, scores / p)
            scores = lucid.where(repeated > 0, penalised, scores)
        # Only the best ``top_k`` can be drawn, so the rest of the vocabulary is left out.
        k = min(self.top_k or scores.numel(), scores.numel())
        best, ids = lucid.topk(scores / self.temperature, k)
        probs = F.softmax(best, dim=-1)
        if self.top_p < 1.0:
            # Keep a token while the mass before it is within top_p; the best always stays.
            before = lucid.cumsum(probs, dim=-1) - probs
            probs = lucid.where(before <= self.top_p, probs, lucid.zeros_like(probs))
            probs = probs / probs.sum()
        return int(ids[lucid.multinomial(probs, 1)].item())
