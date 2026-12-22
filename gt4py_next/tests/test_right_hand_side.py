import gt4py.next as gtx
import numpy as np
import pytest
from gt4py.next.program_processors.runners.dace import run_dace_cpu
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import poly2leg
from numpy_reference import right_hand_side as numpy_right_hand_side

from dg_next.advection import fill_periodic_halo, right_hand_side
from dg_next.dimensions import EX, EY, Mode
from dg_next.reference_element import element_connectivities, reference_element

NX = 5
NY = 4
VELOCITY = (1.0, -0.5)
WAVE_SPEED = 1.0
CELL_SIZE = (0.7, 1.1)

on_all_backends = pytest.mark.parametrize(
    "operator",
    [right_hand_side, right_hand_side.with_backend(run_dace_cpu)],
    ids=["embedded", "dace"],
)


def evaluate_rhs(u_data, degree, operator):
    nx, ny, n_mode = u_data.shape
    halo_data = np.zeros((nx + 2, ny + 2, n_mode))
    halo_data[1:-1, 1:-1] = u_data
    u = gtx.as_field({EX: (-1, nx + 1), EY: (-1, ny + 1), Mode: (0, n_mode)}, halo_data)
    fill_periodic_halo(u)
    out = gtx.zeros({EX: (0, nx), EY: (0, ny), Mode: (0, n_mode)})
    operator(
        u,
        reference_element(degree),
        VELOCITY,
        WAVE_SPEED,
        CELL_SIZE,
        out=out,
        offset_provider=element_connectivities(degree),
    )
    return out.asnumpy()


def local_coefficients(polynomial, coordinate, size):
    coefficients = poly2leg(polynomial(coordinate).coef)
    return np.pad(coefficients, (0, size - coefficients.size))


def polynomial_fields(degree):
    n = degree + 1
    terms = [
        (
            Polynomial(np.array([1.0, 2.0, 3.0, 4.0])[:n]),
            Polynomial(np.array([2.0, -1.0, 0.5, -0.25])[:n]),
        ),
        (
            Polynomial(np.array([-0.5, 0.25, -1.5, 2.0])[:n]),
            Polynomial(np.array([0.75, -2.0, 1.0, 0.5])[:n]),
        ),
    ]
    u = np.zeros((NX, NY, n**2))
    expected = np.zeros_like(u)
    normalization = np.sqrt(np.multiply.outer(2 * np.arange(n) + 1, 2 * np.arange(n) + 1)) / 2.0
    for ix in range(NX):
        for iy in range(NY):
            x = Polynomial([(ix + 0.5) * CELL_SIZE[0], CELL_SIZE[0] / 2.0])
            y = Polynomial([(iy + 0.5) * CELL_SIZE[1], CELL_SIZE[1] / 2.0])
            for f, g in terms:
                fx = local_coefficients(f, x, n)
                gy = local_coefficients(g, y, n)
                dfx = local_coefficients(f.deriv(), x, n)
                dgy = local_coefficients(g.deriv(), y, n)
                u[ix, iy] += (fx[:, None] * gy[None, :] / normalization).ravel()
                derivative_x = dfx[:, None] * gy[None, :] / normalization
                derivative_y = fx[:, None] * dgy[None, :] / normalization
                expected[ix, iy] -= (
                    VELOCITY[0] * derivative_x + VELOCITY[1] * derivative_y
                ).ravel()
    return u, expected


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_random_field(degree, operator):
    u = np.random.default_rng(123 + degree).normal(size=(NX, NY, (degree + 1) ** 2))
    actual = evaluate_rhs(u, degree, operator)
    expected = numpy_right_hand_side(u, degree, VELOCITY, WAVE_SPEED, CELL_SIZE)
    relative_error = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
    assert relative_error < 1e-13


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_exact_derivative(degree, operator):
    u, expected = polynomial_fields(degree)
    actual = evaluate_rhs(u, degree, operator)
    interior = np.s_[1 : NX - 1, 1 : NY - 1]
    relative_error = np.max(np.abs(actual[interior] - expected[interior])) / np.max(
        np.abs(expected[interior])
    )
    assert relative_error < 1e-12
