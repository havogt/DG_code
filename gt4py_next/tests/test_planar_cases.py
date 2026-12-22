import gt4py.next as gtx
import numpy as np
import pytest

from dg_next.dimensions import EX, EY, Mode
from dg_next.planar_cases import vortex
from dg_next.reference_element import reference_element
from dg_next.shallow_water import max_wave_speed

GRAVITY = 1.0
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


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_max_wave_speed_constant_state(degree):
    values = (5.0, 15.0, -20.0)
    n_mode = (degree + 1) ** 2
    coefficients = np.zeros((3, 2, 3, n_mode))
    coefficients[..., 0] = 2.0 * np.asarray(values)[:, None, None]
    domain = {EX: (0, 2), EY: (0, 3), Mode: (0, n_mode)}
    state = tuple(gtx.as_field(domain, component) for component in coefficients)
    expected = np.sqrt(10.0) + 5.0
    assert abs(max_wave_speed(state, reference_element(degree), 2.0) - expected) < 1e-13


def test_vortex_is_periodic():
    y = np.linspace(0.0, 1.0, 101)
    np.testing.assert_allclose(state(0.0, y, TIME), state(1.0, y, TIME), rtol=0, atol=1e-13)
    # farthest from the vortex centre, where the nearest image changes
    x = (0.5 * TIME) % 1.0
    left, right = state(x - 1e-14, y, TIME), state(x + 1e-14, y, TIME)
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-12)
