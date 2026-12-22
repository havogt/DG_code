import gt4py.next as gtx
import numpy as np

from dg_next.dimensions import EX, EY, Mode
from dg_next.reference_element import normalized_legendre


def interpolate(function, degree: int, cells: tuple[int, int], cell_size: tuple[float, float]):
    """Interpolate `function(x, y)` at equally spaced points in every cell of a rectangle."""
    nx, ny = cells
    hx, hy = cell_size
    n = degree + 1
    points = np.linspace(-1.0, 1.0, n)
    x = hx * (np.arange(nx)[:, None] + (points + 1.0) / 2.0)
    y = hy * (np.arange(ny)[:, None] + (points + 1.0) / 2.0)
    values = function(x[:, :, None, None], y[None, None, :, :])

    vandermonde = normalized_legendre(points, degree)
    inverse = np.linalg.inv(vandermonde)
    coefficients = np.einsum("pm,xpyq,qn->xymn", inverse, values, inverse)
    return gtx.as_field(
        {EX: (0, nx), EY: (0, ny), Mode: (0, n**2)},
        coefficients.reshape(nx, ny, n**2),
    )


def l2_norm(u: gtx.Field, cell_size: tuple[float, float]) -> float:
    """Return the exact L2 norm of a modal field on a uniform rectangle."""
    hx, hy = cell_size
    return np.sqrt(hx * hy / 4.0 * np.sum(u.asnumpy() ** 2))
