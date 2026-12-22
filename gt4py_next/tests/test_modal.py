import numpy as np
import pytest
from polynomials import CELL_SIZE, NX, NY, polynomial_fields, polynomial_terms

from dg_next.modal import interpolate, l2_norm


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
    actual = interpolated_polynomial(degree).asnumpy()
    expected, _ = polynomial_fields(degree)
    relative_error = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
    assert relative_error < 1e-12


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
    actual = l2_norm(interpolated_polynomial(degree), CELL_SIZE)
    np.testing.assert_allclose(actual, np.sqrt(expected), rtol=1e-12, atol=0)
