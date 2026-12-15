import numpy as np

from neuralops.data.grf import grf_neumann_2d, grf_periodic_1d


def test_periodic_grf_shape_and_zero_mean() -> None:
    rng = np.random.default_rng(0)
    u = grf_periodic_1d(16, 128, rng)
    assert u.shape == (16, 128)
    np.testing.assert_allclose(u.mean(axis=1), 0.0, atol=1e-12)


def test_periodic_grf_is_resolution_consistent() -> None:
    coarse = grf_periodic_1d(4, 64, np.random.default_rng(3))
    fine = grf_periodic_1d(4, 128, np.random.default_rng(3))
    assert coarse.std() > 0
    assert abs(coarse.std() - fine.std()) / fine.std() < 0.5


def test_neumann_grf_has_flat_boundaries() -> None:
    rng = np.random.default_rng(1)
    s = 129
    psi = grf_neumann_2d(2, s, rng, num_modes=16)
    h = 1.0 / (s - 1)
    edge_slope = np.abs(psi[:, 1, :] - psi[:, 0, :]).max() / h
    interior_slope = np.abs(np.diff(psi, axis=1)).max() / h
    assert psi.shape == (2, s, s)
    assert edge_slope < 0.2 * interior_slope
