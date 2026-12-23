import gt4py.next as gtx
import numpy as np
import pytest
from backends import on_all_backends
from levels import LEVELS, largest_relative_error, on_each_level
from numpy_reference import right_hand_side as numpy_right_hand_side
from polynomials import CELL_SIZE, NX, NY, VELOCITY, polynomial_fields

from dg_next.advection import right_hand_side
from dg_next.dimensions import EX, EY, EZ, Mode
from dg_next.halo import with_periodic_halo
from dg_next.reference_element import element_connectivities, reference_element

WAVE_SPEED = 1.5


def evaluate_rhs(u_data, degree, backend):
    nx, ny, _, n_mode = u_data.shape
    domain = {EX: (0, nx), EY: (0, ny), EZ: (0, LEVELS), Mode: (0, n_mode)}
    u = with_periodic_halo(gtx.as_field(domain, u_data, allocator=backend), allocator=backend)
    out = gtx.zeros(domain, allocator=backend)
    right_hand_side.with_backend(backend)(
        u,
        reference_element(degree, allocator=backend),
        VELOCITY,
        WAVE_SPEED,
        CELL_SIZE,
        out=out,
        offset_provider=element_connectivities(degree, allocator=backend),
    )
    return out.asnumpy()


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_random_field(degree, backend):
    u = np.random.default_rng(123 + degree).normal(size=(NX, NY, LEVELS, (degree + 1) ** 2))
    actual = evaluate_rhs(u, degree, backend)
    expected = on_each_level(
        lambda u: numpy_right_hand_side(u, degree, VELOCITY, WAVE_SPEED, CELL_SIZE), u
    )
    assert largest_relative_error(actual, expected) < 1e-13


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_exact_derivative(degree, backend):
    factors = 1.0 + np.arange(LEVELS)[:, None]
    u, expected = (f[:, :, None] * factors for f in polynomial_fields(degree))
    actual = evaluate_rhs(u, degree, backend)
    interior = np.s_[1 : NX - 1, 1 : NY - 1]
    assert largest_relative_error(actual[interior], expected[interior]) < 1e-12
