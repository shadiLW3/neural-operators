import numpy as np
import pytest

from neuralops.data.darcy import DarcyConfig, generate_darcy, solve_darcy, threshold_coefficient


def _poisson_series(s: int, terms: int = 99) -> np.ndarray:
    x = np.linspace(0.0, 1.0, s)
    u = np.zeros((s, s))
    for m in range(1, terms + 1, 2):
        for n in range(1, terms + 1, 2):
            coef = 16.0 / (np.pi**4 * m * n * (m**2 + n**2))
            u += coef * np.outer(np.sin(m * np.pi * x), np.sin(n * np.pi * x))
    return u


@pytest.mark.parametrize("s", [33, 65])
def test_constant_coefficient_matches_analytic_solution(s: int) -> None:
    u = solve_darcy(np.ones((s, s)))
    exact = _poisson_series(s)
    err = np.linalg.norm(u - exact) / np.linalg.norm(exact)
    assert err < 2e-3


def test_second_order_convergence() -> None:
    errors = []
    for s in (17, 33):
        exact = _poisson_series(s)
        errors.append(np.linalg.norm(solve_darcy(np.ones((s, s))) - exact) / np.linalg.norm(exact))
    assert errors[0] / errors[1] > 3.0


def test_solution_is_positive_with_zero_boundary() -> None:
    rng = np.random.default_rng(0)
    a = threshold_coefficient(rng.standard_normal((21, 21)), 12.0, 3.0)
    u = solve_darcy(a)
    assert np.all(u[1:-1, 1:-1] > 0)
    for edge in (u[0], u[-1], u[:, 0], u[:, -1]):
        np.testing.assert_array_equal(edge, 0.0)


def test_symmetric_coefficient_gives_symmetric_solution() -> None:
    rng = np.random.default_rng(1)
    psi = rng.standard_normal((25, 25))
    a = threshold_coefficient(psi + psi.T, 12.0, 3.0)
    u = solve_darcy(a)
    np.testing.assert_allclose(u, u.T, atol=1e-12)


def test_generate_darcy_shapes() -> None:
    a, u, _ = generate_darcy(DarcyConfig(num_samples=3, s=17))
    assert a.shape == u.shape == (3, 17, 17)
    assert set(np.unique(a)) <= {3.0, 12.0}
