import gt4py.next as gtx
import numpy as np
import pytest
from backends import on_all_backends
from numpy_reference import right_hand_side as numpy_right_hand_side
from polynomials import CELL_SIZE, NX, NY, VELOCITY, polynomial_fields

from dg_next.advection import right_hand_side
from dg_next.dimensions import EX, EY, Mode
from dg_next.halo import with_periodic_halo
from dg_next.reference_element import element_connectivities, reference_element

WAVE_SPEED = 1.5


def evaluate_rhs(u_data, degree, backend):
    nx, ny, n_mode = u_data.shape
    domain = {EX: (0, nx), EY: (0, ny), Mode: (0, n_mode)}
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
    u = np.random.default_rng(123 + degree).normal(size=(NX, NY, (degree + 1) ** 2))
    actual = evaluate_rhs(u, degree, backend)
    expected = numpy_right_hand_side(u, degree, VELOCITY, WAVE_SPEED, CELL_SIZE)
    relative_error = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
    assert relative_error < 1e-13


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_exact_derivative(degree, backend):
    u, expected = polynomial_fields(degree)
    actual = evaluate_rhs(u, degree, backend)
    interior = np.s_[1 : NX - 1, 1 : NY - 1]
    relative_error = np.max(np.abs(actual[interior] - expected[interior])) / np.max(
        np.abs(expected[interior])
    )
    assert relative_error < 1e-12
