import gt4py.next as gtx
import numpy as np
from backends import on_all_backends

from dg_next.dimensions import EX, EY, Mode
from dg_next.halo import with_periodic_halo
from dg_next.runge_kutta import RUNGE_KUTTA, runge_kutta_step

NX = 3
NY = 4
N_MODE = 2
DOMAIN = {EX: (0, NX), EY: (0, NY), Mode: (0, N_MODE)}


def random_field(backend):
    data = np.random.default_rng(42).normal(size=(NX, NY, N_MODE))
    return data, gtx.as_field(DOMAIN, data, allocator=backend)


@on_all_backends
def test_with_periodic_halo(backend):
    data, u = random_field(backend)
    padded = with_periodic_halo(u, allocator=backend)
    expected = np.pad(data, ((1, 1), (1, 1), (0, 0)), mode="wrap")
    np.testing.assert_allclose(padded.asnumpy(), expected, rtol=1e-13, atol=0)
    assert type(padded.ndarray) is type(u.ndarray)


@on_all_backends
def test_runge_kutta_step(backend):
    data, u = random_field(backend)
    dt = 0.5
    result = runge_kutta_step(u, dt, RUNGE_KUTTA[4], lambda value: -1.0 * value)
    z = dt
    polynomial = 1.0 - z + z**2 / 2.0 - z**3 / 6.0 + z**4 / 24.0
    np.testing.assert_allclose(result.asnumpy(), polynomial * data, rtol=1e-13, atol=0)
    assert type(result.ndarray) is type(u.ndarray)
