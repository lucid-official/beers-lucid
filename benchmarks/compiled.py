"""``lucid.compile`` against eager, part by part: ``python -m benchmarks.compiled --size 512``.

The decoder is compiled one layer at a time; as a single program it needs far more memory.
"""

import argparse
import time

import numpy as np

import lucid
import lucid.nn as nn
from lucid.utils.cache import DynamicCache

from beers_lucid import BeersPipeline, Sampling
from beers_lucid.layers import Rope
from benchmarks._memory import Peak

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default="weights/Beers-base")
parser.add_argument("--size", type=int, default=512)
parser.add_argument("--limit", type=float, default=24.0, help="stop above this, in GB")
args = parser.parse_args()


class DecoderLayer(nn.Module):
    """One decoder layer, tensors in and a tensor out."""

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.block = block

    def forward(self, x, cos, sin, ids, mask, k, v):
        prefix = DynamicCache()
        prefix.update(k, v, 0)
        return self.block(x, Rope(cos, sin, ids), mask, prefix, 0)


def timed(call, repeats: int = 7) -> float:
    """Median milliseconds, without the first two calls."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        lucid.eval(call())
        lucid.metal.synchronize()
        times.append(time.perf_counter() - start)
    return float(np.median(times[2:])) * 1e3


def row(name: str, eager, compiled) -> None:
    before = timed(eager)
    lucid.metal.empty_cache()
    lucid.metal.reset_peak_memory_stats()
    held = lucid.metal.memory_allocated()
    after = timed(compiled)
    grown = (lucid.metal.max_memory_allocated() - held) / 1e9
    print(
        f"| {name} | {before:.0f} ms | {after:.0f} ms | +{grown:.1f} GB |", flush=True
    )


with Peak(args.limit), lucid.no_grad():
    pipe = BeersPipeline(args.weights)
    m, g = pipe.model, args.size // 16
    turns = [pipe.user("A red fox in the snow.")]
    canvas, _, _ = pipe._canvases(turns, Sampling(height=g, width=g), "")
    x = lucid.randn(1, g * g, 768, device="metal")
    t = lucid.tensor([500.0], device="metal")
    merged, patches = m.vision(x, g, g)
    hidden = m.canvas_hidden(merged, t, canvas)
    patches, times = patches.expand(2, *patches.shape[1:]), t.expand(2)
    tokens = lucid.randn(2, 1 + g * g // 4, m.config.text.hidden_size, device="metal")
    rope, kv = canvas.rope, canvas.prefix.cache
    lucid.eval(merged, hidden)

    def decoder(layers):
        def call():
            h = tokens
            for i, layer in enumerate(layers):
                h = layer(h, rope.cos, rope.sin, rope.ids, canvas.mask, *kv[i])
            return m.text.norm(h)

        return call

    print(
        f"| {args.size}² | eager | compiled | extra Metal memory |\n|---|---|---|---|"
    )
    vision = lucid.compile(lambda a: m.vision(a, g, g)[0])
    row("vision tower", lambda: m.vision(x, g, g)[0], lambda: vision(x))
    head = lucid.compile(lambda a, b, c: m.head(a, b, c, g, g))
    inputs = (hidden, patches, times)
    row("pixel head", lambda: m.head(*inputs, g, g), lambda: head(*inputs))
    del vision, head
    lucid.metal.empty_cache()
    layers = [DecoderLayer(b) for b in m.text.layers]
    row(
        "decoder, per layer",
        decoder(layers),
        decoder([lucid.compile(b) for b in layers]),
    )
