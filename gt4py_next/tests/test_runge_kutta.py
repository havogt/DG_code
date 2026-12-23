import gt4py.next as gtx
import numpy as np
import pytest
from backends import on_all_backends

from dg_next.dimensions import Mode
from dg_next.runge_kutta import RUNGE_KUTTA, runge_kutta_step


def integrate(u0, order, steps):
    u = gtx.as_field((Mode,), u0)
    dt = 1.0 / steps
    for _ in range(steps):
        u = runge_kutta_step(u, dt, RUNGE_KUTTA[order], lambda value: -(value * value))
    return u.asnumpy()


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_order(order):
    u0 = np.array([0.5, 1.0, 2.0])
    exact = u0 / (1.0 + u0)
    error_n = np.max(np.abs(integrate(u0, order, 32) - exact))
    error_2n = np.max(np.abs(integrate(u0, order, 64) - exact))
    observed_order = np.log2(error_n / error_2n)
    assert observed_order == pytest.approx(order, abs=0.1)


@on_all_backends
def test_tuple_state(backend):
    """z' = i z for z = x + i y; one step multiplies z by the Taylor polynomial of exp(i dt)."""
    dt = 0.5
    initial = tuple(
        gtx.as_field((Mode,), np.array(values), allocator=backend)
        for values in ([1.0, 0.0], [0.0, 1.0])
    )
    x, y = runge_kutta_step(initial, dt, RUNGE_KUTTA[4], lambda u: (-u[1], u[0]))
    factor = 1 + 1j * dt - dt**2 / 2 - 1j * dt**3 / 6 + dt**4 / 24
    np.testing.assert_allclose(x.asnumpy() + 1j * y.asnumpy(), factor * np.array([1, 1j]))
    assert type(x.ndarray) is type(y.ndarray) is type(initial[0].ndarray)
