import gt4py.next as gtx
import numpy as np
import pytest
from levels import LEVELS
from numpy.polynomial.legendre import leggauss, legvander

from dg_next.dimensions import EX, EY, K, Mode
from dg_next.planar_cases import cosine_bell, vortex
from dg_next.reference_element import reference_element
from dg_next.shallow_water import max_wave_speed

GRAVITY = 2.0
POINTS = 200
TIME = 0.3
STEP = 1e-3


def state(x, y, t):
    """(h, hu, hv), shape (3, ...)."""
    return np.stack(vortex(x, y, t, GRAVITY))


def fluxes(q):
    """x flux (hu, hu u + g h^2 / 2, hv u); y flux (hv, hu v, hv v + g h^2 / 2)."""
    h, hu, hv = q
    u = hu / h
    v = hv / h
    pressure = 0.5 * GRAVITY * h * h
    return (
        np.stack([hu, hu * u + pressure, hv * u]),
        np.stack([hv, hu * v, hv * v + pressure]),
    )


def test_cosine_bell():
    x, y = np.random.default_rng(3).uniform(0.35, 0.65, (2, POINTS))
    r = np.hypot(x - 0.5, y - 0.5)
    inside = r < 0.1
    assert 0 < np.count_nonzero(inside) < POINTS
    expected = np.zeros(POINTS)
    expected[inside] = np.cos(5.0 * np.pi * r[inside]) ** 2
    np.testing.assert_allclose(cosine_bell(x, y), expected, rtol=0, atol=1e-14)


def test_vortex_satisfies_the_shallow_water_equations():
    rng = np.random.default_rng(2026)
    x = rng.uniform(0.0, 1.0, POINTS)
    y = rng.uniform(0.0, 1.0, POINTS)

    def stencil(function, axis):
        """4th-order central difference of `function(x, y, t)` in the direction `axis`."""

        def shifted(offset):
            coordinates = [x, y, np.full_like(x, TIME)]
            coordinates[axis] = coordinates[axis] + offset * STEP
            return coordinates

        return sum(
            weight * function(*shifted(offset))
            for offset, weight in ((2.0, -1.0), (1.0, 8.0), (-1.0, -8.0), (-2.0, 1.0))
        ) / (12.0 * STEP)

    d_state_dt = stencil(state, 2)
    d_flux_x_dx = stencil(lambda x, y, t: fluxes(state(x, y, t))[0], 0)
    d_flux_y_dy = stencil(lambda x, y, t: fluxes(state(x, y, t))[1], 1)
    residual = d_state_dt + d_flux_x_dx + d_flux_y_dy
    assert np.max(np.abs(residual)) < 1e-6


def test_vortex_moves_with_the_mean_flow():
    x, y = np.random.default_rng(7).uniform(0.0, 1.0, (2, POINTS))
    moved = state(x + 0.5 * TIME, y + 0.25 * TIME, TIME)
    np.testing.assert_allclose(moved, state(x, y, 0.0), rtol=0, atol=1e-12)


def test_vortex_is_periodic():
    s = np.linspace(0.0, 1.0, 101)
    # the centre is on the boundary in x at t = 1 and on the boundary in y at t = 2
    np.testing.assert_allclose(state(0.0, s, 1.0), state(1.0, s, 1.0), rtol=0, atol=1e-13)
    np.testing.assert_allclose(state(s, 0.0, 2.0), state(s, 1.0, 2.0), rtol=0, atol=1e-13)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_max_wave_speed(degree):
    n = degree + 1
    rng = np.random.default_rng(degree)
    coefficients = 0.1 * rng.normal(size=(3, 2, 3, n, n, LEVELS))
    coefficients[..., 0, 0, :] += 2.0 * np.array([5.0, 15.0, -20.0])[:, None, None, None]
    points, _ = leggauss(n)
    values = legvander(points, degree) * np.sqrt(np.arange(n) + 0.5)
    h, hu, hv = np.einsum("cxymnk,am,bn->cxyabk", coefficients, values, values)
    expected = np.max(np.sqrt(GRAVITY * h) + np.sqrt((hu / h) ** 2 + (hv / h) ** 2))

    domain = {EX: (0, 2), EY: (0, 3), Mode: (0, n**2), K: (0, LEVELS)}
    fields = tuple(gtx.as_field(domain, c.reshape(2, 3, n**2, LEVELS)) for c in coefficients)
    actual = max_wave_speed(fields, reference_element(degree), GRAVITY)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)
