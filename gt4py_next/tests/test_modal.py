import gt4py.next as gtx
import numpy as np
import pytest
from numpy.polynomial.legendre import leggrid2d
from polynomials import CELL_SIZE, NX, NY, polynomial_fields, polynomial_terms

from dg_next.modal import integral, interpolate, l2_norm


def with_doubled_level(u):
    """The one level of `u`, and twice its values on a second one."""
    values = np.multiply.outer(u.asnumpy()[..., 0], [1.0, 2.0])
    return gtx.as_field(u.domain.dims, values)


def interpolated_polynomial(degree):
    terms = polynomial_terms(degree)
    return interpolate(
        lambda x, y: sum(f(x) * g(y) for f, g in terms),
        degree,
        (NX, NY),
        CELL_SIZE,
    )


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_interpolate(degree):
    actual = interpolated_polynomial(degree).asnumpy()[..., 0]
    expected, _ = polynomial_fields(degree)
    relative_error = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
    assert relative_error < 1e-12


@pytest.mark.parametrize("origin", [(0.0, 0.0), (0.3, -0.7)], ids=["default", "shifted"])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_interpolation_points(degree, origin):
    def function(x, y):
        return np.sin(x) * np.exp(-y)

    n = degree + 1
    points = np.linspace(-1, 1, n)
    normalization = np.sqrt(np.outer(2 * np.arange(n) + 1, 2 * np.arange(n) + 1)) / 2
    u = interpolate(function, degree, (NX, NY), CELL_SIZE, origin).asnumpy()[..., 0]
    for ix in range(NX):
        for iy in range(NY):
            x = origin[0] + (ix + 0.5 + points / 2) * CELL_SIZE[0]
            y = origin[1] + (iy + 0.5 + points / 2) * CELL_SIZE[1]
            values = leggrid2d(points, points, u[ix, iy].reshape(n, n) * normalization)
            np.testing.assert_allclose(values, function(x[:, None], y[None, :]), rtol=0, atol=1e-13)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_l2_norm(degree):
    expected = 0.0
    for f, g in polynomial_terms(degree):
        for h, k in polynomial_terms(degree):
            integral_x = (f * h).integ()
            integral_y = (g * k).integ()
            expected += (integral_x(NX * CELL_SIZE[0]) - integral_x(0.0)) * (
                integral_y(NY * CELL_SIZE[1]) - integral_y(0.0)
            )
    actual = l2_norm(with_doubled_level(interpolated_polynomial(degree)), CELL_SIZE)
    np.testing.assert_allclose(actual, np.sqrt((1 + 4) * expected), rtol=1e-12, atol=0)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_integral(degree):
    expected = 0.0
    for f, g in polynomial_terms(degree):
        integral_x, integral_y = f.integ(), g.integ()
        expected += (integral_x(NX * CELL_SIZE[0]) - integral_x(0.0)) * (
            integral_y(NY * CELL_SIZE[1]) - integral_y(0.0)
        )
    actual = integral(with_doubled_level(interpolated_polynomial(degree)), CELL_SIZE)
    np.testing.assert_allclose(actual, (1 + 2) * expected, rtol=1e-12, atol=0)
