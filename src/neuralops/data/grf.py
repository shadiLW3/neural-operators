from __future__ import annotations

import numpy as np


def grf_periodic_1d(
    num_samples: int,
    n: int,
    rng: np.random.Generator,
    sigma: float = 25.0,
    tau: float = 5.0,
    alpha: float = 2.0,
) -> np.ndarray:
    m = np.arange(n // 2 + 1)
    wavenumber = 2.0 * np.pi * m
    eigenvalues = sigma**2 * (wavenumber**2 + tau**2) ** (-alpha)
    eigenvalues[0] = 0.0
    real = rng.standard_normal((num_samples, m.size))
    imag = rng.standard_normal((num_samples, m.size))
    coeffs = np.sqrt(eigenvalues / 2.0) * (real + 1j * imag)
    if n % 2 == 0:
        coeffs[:, -1] = np.sqrt(eigenvalues[-1]) * real[:, -1]
    return np.fft.irfft(coeffs * n, n=n, axis=-1)


def grf_neumann_2d(
    num_samples: int,
    s: int,
    rng: np.random.Generator,
    tau: float = 3.0,
    alpha: float = 2.0,
    num_modes: int | None = None,
) -> np.ndarray:
    k = np.arange(num_modes if num_modes is not None else s)
    k1, k2 = np.meshgrid(k, k, indexing="ij")
    scale = tau ** (alpha - 1.0) * (np.pi**2 * (k1**2 + k2**2) + tau**2) ** (-alpha / 2.0)
    scale[0, 0] = 0.0
    x = np.linspace(0.0, 1.0, s)
    basis = np.cos(np.pi * np.outer(x, k))
    xi = rng.standard_normal((num_samples, k.size, k.size))
    coeffs = scale[None] * xi
    return np.einsum("ik,bkl,jl->bij", basis, coeffs, basis, optimize=True)
