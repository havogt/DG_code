import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import poly2leg

NX = 5
NY = 4
VELOCITY = (1.0, -0.5)
CELL_SIZE = (0.7, 1.1)


def polynomial_terms(degree):
    n = degree + 1
    return [
        (
            Polynomial(np.array([1.0, 2.0, 3.0, 4.0])[:n]),
            Polynomial(np.array([2.0, -1.0, 0.5, -0.25])[:n]),
        ),
        (
            Polynomial(np.array([-0.5, 0.25, -1.5, 2.0])[:n]),
            Polynomial(np.array([0.75, -2.0, 1.0, 0.5])[:n]),
        ),
    ]


def local_coefficients(polynomial, coordinate, size):
    coefficients = poly2leg(polynomial(coordinate).coef)
    return np.pad(coefficients, (0, size - coefficients.size))


def polynomial_fields(degree):
    n = degree + 1
    u = np.zeros((NX, NY, n**2))
    expected = np.zeros_like(u)
    normalization = np.sqrt(np.multiply.outer(2 * np.arange(n) + 1, 2 * np.arange(n) + 1)) / 2.0
    for ix in range(NX):
        for iy in range(NY):
            x = Polynomial([(ix + 0.5) * CELL_SIZE[0], CELL_SIZE[0] / 2.0])
            y = Polynomial([(iy + 0.5) * CELL_SIZE[1], CELL_SIZE[1] / 2.0])
            for f, g in polynomial_terms(degree):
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
