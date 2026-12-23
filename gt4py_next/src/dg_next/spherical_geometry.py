from typing import NamedTuple

import gt4py.next as gtx
import numpy as np
from numpy.polynomial import legendre

from dg_next.dimensions import EY, M2MDim, Mode, QuadPoint
from dg_next.reference_element import reference_element


class SphericalGeometry(NamedTuple):
    """
    Geometry of `rows` latitude bands of equal size covering [-pi/2, pi/2]; row 0 touches the
    south pole, and the elements are uniform in longitude.

    `cos_north` holds the cosine at the northern face of each row and, at EY = -1, at the southern
    face of row 0. It is exactly zero at both poles. `inverse_mass` is, per row, the inverse of
    M_ij = sum_q w_q phi_i(q) phi_j(q) cos(theta_q) on the reference element [-1, 1]^2; the
    mass matrix of the element is hx hy / 4 times M.
    """

    cos_quad: gtx.Field[[EY, QuadPoint], gtx.float64]
    sin_quad: gtx.Field[[EY, QuadPoint], gtx.float64]
    cos_north: gtx.Field[[EY], gtx.float64]
    inverse_mass: gtx.Field[[EY, Mode, M2MDim], gtx.float64]


def spherical_geometry(degree: int, rows: int, allocator=None) -> SphericalGeometry:
    """Tabulate the geometry of the latitude bands for elements of the given degree."""
    element = reference_element(degree)
    n = degree + 1
    nodes, _ = legendre.leggauss(n)
    band = np.pi / rows

    # quadrature point q = m * n + i has latitude coordinate nodes[q % n]
    eta = np.tile(nodes, n)
    theta = -np.pi / 2 + (np.arange(rows)[:, None] + (eta + 1.0) / 2.0) * band

    cos_north = np.cos(-np.pi / 2 + np.arange(rows + 1) * band)
    # cos(pi / 2) is not exactly zero in floating point
    cos_north[0] = 0.0
    cos_north[-1] = 0.0

    phi = element.phi.asnumpy()
    weight = element.quad_weight.asnumpy()
    cos_theta = np.cos(theta)
    inverse_mass = np.stack(
        [np.linalg.inv(phi.T @ (phi * (weight * cos_theta[j])[:, None])) for j in range(rows)]
    )

    as_field = gtx.as_field.partial(allocator=allocator)
    return SphericalGeometry(
        cos_quad=as_field({EY: (0, rows), QuadPoint: (0, n**2)}, cos_theta),
        sin_quad=as_field({EY: (0, rows), QuadPoint: (0, n**2)}, np.sin(theta)),
        cos_north=as_field({EY: (-1, rows)}, cos_north),
        inverse_mass=as_field({EY: (0, rows), Mode: (0, n**2), M2MDim: (0, n**2)}, inverse_mass),
    )
