from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from neuralops.data.grf import grf_neumann_2d


@dataclass(frozen=True)
class DarcyConfig:
    num_samples: int = 1200
    s: int = 85
    high: float = 12.0
    low: float = 3.0
    forcing: float = 1.0
    seed: int = 0


def threshold_coefficient(psi: np.ndarray, high: float, low: float) -> np.ndarray:
    return np.where(psi >= 0.0, high, low)


def darcy_matrix(a: np.ndarray) -> sp.csc_matrix:
    s = a.shape[0]
    h = 1.0 / (s - 1)
    m = s - 2
    idx = np.arange(m * m).reshape(m, m)
    center = a[1:-1, 1:-1]
    east = 0.5 * (center + a[2:, 1:-1])
    west = 0.5 * (center + a[:-2, 1:-1])
    north = 0.5 * (center + a[1:-1, 2:])
    south = 0.5 * (center + a[1:-1, :-2])
    rows = [idx.ravel()]
    cols = [idx.ravel()]
    vals = [(east + west + north + south).ravel()]
    for coef, shift in ((east, (1, 0)), (west, (-1, 0)), (north, (0, 1)), (south, (0, -1))):
        ii, jj = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        ni, nj = ii + shift[0], jj + shift[1]
        valid = (ni >= 0) & (ni < m) & (nj >= 0) & (nj < m)
        rows.append(idx[ii[valid], jj[valid]])
        cols.append(idx[ni[valid], nj[valid]])
        vals.append(-coef[valid])
    matrix = sp.coo_matrix(
        (np.concatenate(vals) / h**2, (np.concatenate(rows), np.concatenate(cols))),
        shape=(m * m, m * m),
    )
    return matrix.tocsc()


def solve_darcy(a: np.ndarray, forcing: float = 1.0) -> np.ndarray:
    s = a.shape[0]
    m = s - 2
    rhs = np.full(m * m, forcing)
    interior = spla.spsolve(darcy_matrix(a), rhs)
    u = np.zeros((s, s))
    u[1:-1, 1:-1] = interior.reshape(m, m)
    return u


def generate_darcy(config: DarcyConfig) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(config.seed)
    psi = grf_neumann_2d(config.num_samples, config.s, rng)
    a = threshold_coefficient(psi, config.high, config.low)
    u = np.empty_like(a)
    start = time.perf_counter()
    for i in range(config.num_samples):
        u[i] = solve_darcy(a[i], config.forcing)
    seconds = time.perf_counter() - start
    return a.astype(np.float32), u.astype(np.float32), seconds
