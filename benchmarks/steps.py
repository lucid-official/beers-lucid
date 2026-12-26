"""Time per denoising step and memory by resolution: ``python -m benchmarks.steps [--sizes 256 512 1024]``."""

import argparse
import time

import numpy as np

import lucid
from beers_lucid import BeersPipeline, Sampling
from benchmarks._memory import Peak

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default="weights/Beers-base")
parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024])
parser.add_argument("--steps", type=int, default=8)
parser.add_argument(
    "--limit", type=float, default=22.0, help="stop above this footprint in GB"
)
args = parser.parse_args()

with Peak(args.limit) as peak:
    start = time.perf_counter()
    pipe = BeersPipeline(args.weights)
    print(
        f"load {time.perf_counter() - start:.1f} s, peak footprint {peak.gb:.1f} GB\n"
    )
print(
    "| size | s / step | 75 steps | peak Metal | peak footprint |\n|---|---|---|---|---|"
)
for size in args.sizes:
    lucid.metal.empty_cache()
    lucid.metal.reset_peak_memory_stats()
    marks = []
    grid = size // 16
    with Peak(args.limit) as peak:
        settings = Sampling(height=grid, width=grid, steps=args.steps, seed=1)
        pipe.generate(
            "A red fox in the snow.",
            settings,
            progress=lambda *_: marks.append(time.perf_counter()),
        )
    step = float(np.median(np.diff(marks)))
    metal = lucid.metal.max_memory_allocated() / 1e9
    print(
        f"| {size}² | {step:.3f} | {75 * step:.0f} s | {metal:.1f} GB | {peak.gb:.1f} GB |",
        flush=True,
    )
