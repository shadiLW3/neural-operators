from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from neuralops.data.grf import grf_periodic_1d


@dataclass(frozen=True)
class BurgersConfig:
    num_samples: int = 1200
    n: int = 1024
    viscosity: float = 0.01
    final_time: float = 1.0
    dt: float = 1e-3
    seed: int = 0
    chunk_size: int = 200


def _nonlinear(u_hat: np.ndarray, ik: np.ndarray, mask: np.ndarray, n: int) -> np.ndarray:
    u = np.fft.irfft(u_hat * mask, n=n, axis=-1)
    return -0.5 * ik * np.fft.rfft(u * u, axis=-1) * mask


def solve_burgers(u0: np.ndarray, viscosity: float, final_time: float, dt: float) -> np.ndarray:
    u0 = np.atleast_2d(u0)
    n = u0.shape[-1]
    steps = round(final_time / dt)
    h = final_time / steps
    m = np.arange(n // 2 + 1)
    k = 2.0 * np.pi * m
    ik = 1j * k
    mask = (m <= n // 3).astype(np.float64)
    linear = -viscosity * k**2
    e_full = np.exp(linear * h)
    e_half = np.exp(linear * h / 2.0)
    u_hat = np.fft.rfft(u0, axis=-1)
    for _ in range(steps):
        k1 = _nonlinear(u_hat, ik, mask, n)
        k2 = _nonlinear(e_half * (u_hat + 0.5 * h * k1), ik, mask, n)
        k3 = _nonlinear(e_half * u_hat + 0.5 * h * k2, ik, mask, n)
        k4 = _nonlinear(e_full * u_hat + h * e_half * k3, ik, mask, n)
        u_hat = e_full * u_hat + (h / 6.0) * (e_full * k1 + 2.0 * e_half * (k2 + k3) + k4)
    return np.fft.irfft(u_hat, n=n, axis=-1)


def generate_burgers(config: BurgersConfig) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(config.seed)
    a = grf_periodic_1d(config.num_samples, config.n, rng)
    u = np.empty_like(a)
    start = time.perf_counter()
    for i in range(0, config.num_samples, config.chunk_size):
        sl = slice(i, i + config.chunk_size)
        u[sl] = solve_burgers(a[sl], config.viscosity, config.final_time, config.dt)
    seconds = time.perf_counter() - start
    return a.astype(np.float32), u.astype(np.float32), seconds
