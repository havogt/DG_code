import gt4py.next as gtx
import numpy as np
from backends import on_all_backends
from levels import LEVELS

from dg_next.dimensions import EX, EY, EZ, Mode
from dg_next.halo import with_periodic_halo

NX = 3
NY = 4
N_MODE = 2


@on_all_backends
def test_with_periodic_halo(backend):
    data = np.random.default_rng(42).normal(size=(NX, NY, LEVELS, N_MODE))
    domain = {EX: (0, NX), EY: (0, NY), EZ: (0, LEVELS), Mode: (0, N_MODE)}
    u = gtx.as_field(domain, data, allocator=backend)
    padded = with_periodic_halo(u, allocator=backend)
    expected = np.pad(data, ((1, 1), (1, 1), (0, 0), (0, 0)), mode="wrap")
    np.testing.assert_array_equal(padded.asnumpy(), expected)
    assert type(padded.ndarray) is type(u.ndarray)
