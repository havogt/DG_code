import gt4py.next as gtx
import numpy as np
import pytest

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
