import numpy as np

from neuralops.data.burgers import BurgersConfig, generate_burgers, solve_burgers
from neuralops.data.grf import grf_periodic_1d


def _initial(n: int, samples: int = 3) -> np.ndarray:
    return grf_periodic_1d(samples, n, np.random.default_rng(0))


def test_mean_is_conserved() -> None:
    u0 = _initial(256) + 0.3
    u1 = solve_burgers(u0, viscosity=0.01, final_time=0.5, dt=1e-3)
    np.testing.assert_allclose(u1.mean(axis=1), u0.mean(axis=1), atol=1e-10)


def test_energy_decays() -> None:
    u0 = _initial(256)
    u_half = solve_burgers(u0, viscosity=0.01, final_time=0.5, dt=1e-3)
    u_full = solve_burgers(u0, viscosity=0.01, final_time=1.0, dt=1e-3)
    energy = [np.linalg.norm(u, axis=1) for u in (u0, u_half, u_full)]
    assert np.all(energy[1] < energy[0])
    assert np.all(energy[2] < energy[1])


def test_grid_refinement_converges() -> None:
    fine_u0 = _initial(1024)
    fine = solve_burgers(fine_u0, viscosity=0.01, final_time=1.0, dt=1e-3)
    coarse = solve_burgers(fine_u0[:, ::2], viscosity=0.01, final_time=1.0, dt=1e-3)
    err = np.linalg.norm(coarse - fine[:, ::2], axis=1) / np.linalg.norm(fine[:, ::2], axis=1)
    assert err.max() < 1e-3


def test_generate_returns_float32_pairs() -> None:
    a, u, seconds = generate_burgers(BurgersConfig(num_samples=4, n=128, dt=2e-3))
    assert a.shape == u.shape == (4, 128)
    assert a.dtype == u.dtype == np.float32
    assert seconds >= 0.0
