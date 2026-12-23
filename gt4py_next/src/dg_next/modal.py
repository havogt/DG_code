import gt4py.next as gtx
import numpy as np

from dg_next.dimensions import EX, EY, EZ, Mode
from dg_next.reference_element import normalized_legendre


def interpolate(
    function,
    degree: int,
    cells: tuple[int, int],
    cell_size: tuple[float, float],
    origin: tuple[float, float] = (0.0, 0.0),
    allocator=None,
):
    """
    Modal coefficients of the polynomials that interpolate `function(x, y)`, on one level.

    Each element has (degree + 1)^2 equally spaced interpolation points, including its edges.
    `origin` is the coordinate of the lower left corner of element (0, 0).
    """
    nx, ny = cells
    hx, hy = cell_size
    n = degree + 1
    points = np.linspace(-1.0, 1.0, n)
    x = origin[0] + hx * (np.arange(nx)[:, None] + (points + 1.0) / 2.0)
    y = origin[1] + hy * (np.arange(ny)[:, None] + (points + 1.0) / 2.0)
    # element in x, point in xi, element in y, point in eta
    values = function(x[:, :, None, None], y[None, None, :, :])

    to_modal = np.linalg.inv(normalized_legendre(points, degree).T)
    coefficients = np.einsum("mp,xpyq,nq->xymn", to_modal, values, to_modal)
    return gtx.as_field(
        {EX: (0, nx), EY: (0, ny), EZ: (0, 1), Mode: (0, n**2)},
        coefficients.reshape(nx, ny, 1, n**2),
        allocator=allocator,
    )


def l2_norm(u: gtx.Field, cell_size: tuple[float, float]) -> float:
    """Return the exact L2 norm, over all levels, of a modal field on a uniform rectangle."""
    hx, hy = cell_size
    return np.sqrt(hx * hy / 4.0 * np.sum(u.asnumpy() ** 2))


def integral(u: gtx.Field, cell_size: tuple[float, float]) -> float:
    """Return the integral of a modal field, over all levels; mode 0 is twice the element mean."""
    hx, hy = cell_size
    return float(np.sum(u.asnumpy()[..., 0]) * hx * hy / 2.0)
