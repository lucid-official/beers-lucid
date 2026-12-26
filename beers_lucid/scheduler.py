"""Flow-matching Euler sampler of the release, on lucid's scheduler contract."""

import math
from typing import override

import numpy as np

import lucid
from lucid import Tensor
from lucid.models.generative import DiffusionScheduler

SIGMA_MIN = 0.003 / 1.002


class FlowMatchScheduler(DiffusionScheduler):
    r"""Euler steps of :math:`x_\sigma = (1-\sigma)x_0 + \sigma\epsilon` from a clean-image prediction.

    ``kappa`` makes the grid dense at both ends, ``shift`` moves it towards the noise.
    ``step`` takes the *index* of the step, not a time.
    """

    def __init__(self, num_steps: int, shift: float = 3.0, kappa: float = 0.35) -> None:
        if not 0.0 <= kappa < 1.0:
            raise ValueError(f"kappa must be in [0, 1), got {kappa}")
        self.num_train_timesteps = 1000
        self.shift, self.kappa = float(shift), float(kappa)
        self.set_timesteps(num_steps)

    @override
    def set_timesteps(self, num_inference_steps: int, *, device: object = None) -> None:
        if num_inference_steps < 1:
            raise ValueError("at least one step is needed")
        grid = []
        for i in range(num_inference_steps):
            u = i / num_inference_steps
            x = 1 - (u - self.kappa * math.sin(2 * math.pi * u) / (2 * math.pi)) * (
                1 - SIGMA_MIN
            )
            grid.append(self.shift * x / (1 + (self.shift - 1) * x))
        # The release keeps the grid in float32; the last step lands on zero.
        self.sigmas = [float(s) for s in np.asarray(grid, dtype=np.float32)] + [0.0]
        times = np.asarray(self.sigmas[:-1], dtype=np.float32) * np.float32(
            self.num_train_timesteps
        )
        self.timesteps = lucid.tensor(times, device=device)

    @override
    def add_noise(self, original: Tensor, noise: Tensor, timesteps: Tensor) -> Tensor:
        sigma = (timesteps / self.num_train_timesteps).reshape(
            -1, *([1] * (original.ndim - 1))
        )
        return original * (1.0 - sigma) + noise * sigma

    @override
    def step(self, model_output: Tensor, timestep: int, sample: Tensor) -> Tensor:
        sigma, following = self.sigmas[timestep], self.sigmas[timestep + 1]
        return sample + (sample - model_output) / sigma * (following - sigma)


def noise_scale(h: int, w: int) -> float:
    """Resolution-dependent scale of the starting noise, for a grid of ``h x w`` patches."""
    return min(math.sqrt(h * w / 256.0), 4.0)
