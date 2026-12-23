from typing import NamedTuple

import gt4py.next as gtx
import numpy as np
from numpy.polynomial import legendre

from dg_next.dimensions import (
    F2M,
    M2F,
    M2M,
    M2Q,
    Q2M,
    F2MDim,
    FacePoint,
    M2FDim,
    M2QDim,
    Mode,
    Q2MDim,
    QuadPoint,
)


class ReferenceElement(NamedTuple):
    """
    Orthonormal tensor-product Legendre basis on [-1, 1]^2, tabulated at Gauss-Legendre points.

    Mode m * (degree + 1) + n is of degree m in xi and n in eta; quadrature points are numbered
    the same way. A face has degree + 1 points. The `_T` tables are the transposed ones, with
    modes as rows and points as columns.
    """

    phi: gtx.Field[[QuadPoint, Q2MDim], gtx.float64]
    phi_west: gtx.Field[[FacePoint, F2MDim], gtx.float64]
    phi_east: gtx.Field[[FacePoint, F2MDim], gtx.float64]
    phi_south: gtx.Field[[FacePoint, F2MDim], gtx.float64]
    phi_north: gtx.Field[[FacePoint, F2MDim], gtx.float64]
    quad_weight: gtx.Field[[QuadPoint], gtx.float64]
    face_weight: gtx.Field[[FacePoint], gtx.float64]
    dphi_dxi: gtx.Field[[Mode, M2QDim], gtx.float64]
    dphi_deta: gtx.Field[[Mode, M2QDim], gtx.float64]
    phi_T: gtx.Field[[Mode, M2QDim], gtx.float64]
    phi_west_T: gtx.Field[[Mode, M2FDim], gtx.float64]
    phi_east_T: gtx.Field[[Mode, M2FDim], gtx.float64]
    phi_south_T: gtx.Field[[Mode, M2FDim], gtx.float64]
    phi_north_T: gtx.Field[[Mode, M2FDim], gtx.float64]


def normalized_legendre(points, degree: int, derivative: int = 0) -> np.ndarray:
    """Orthonormal 1D Legendre basis or a derivative of it; rows are modes, columns are points."""
    normalization = np.sqrt((2 * np.arange(degree + 1) + 1) / 2)
    coefficients = legendre.legder(np.diag(normalization), derivative)
    return legendre.legval(points, coefficients)


def reference_element(degree: int, allocator=None) -> ReferenceElement:
    """Tabulate the basis of the given degree in each direction."""
    n = degree + 1
    points, weights = legendre.leggauss(n)
    values = normalized_legendre(points, degree)
    derivatives = normalized_legendre(points, degree, derivative=1)
    west = normalized_legendre([-1.0], degree)
    east = normalized_legendre([1.0], degree)

    # rows: modes, columns: points
    phi = np.kron(values, values)
    dphi_dxi = np.kron(derivatives, values)
    dphi_deta = np.kron(values, derivatives)
    phi_west = np.kron(west, values)
    phi_east = np.kron(east, values)
    phi_south = np.kron(values, west)
    phi_north = np.kron(values, east)

    as_field = gtx.as_field.partial(allocator=allocator)
    return ReferenceElement(
        phi=as_field((QuadPoint, Q2MDim), phi.T),
        phi_west=as_field((FacePoint, F2MDim), phi_west.T),
        phi_east=as_field((FacePoint, F2MDim), phi_east.T),
        phi_south=as_field((FacePoint, F2MDim), phi_south.T),
        phi_north=as_field((FacePoint, F2MDim), phi_north.T),
        quad_weight=as_field((QuadPoint,), np.kron(weights, weights)),
        face_weight=as_field((FacePoint,), weights),
        dphi_dxi=as_field((Mode, M2QDim), dphi_dxi),
        dphi_deta=as_field((Mode, M2QDim), dphi_deta),
        phi_T=as_field((Mode, M2QDim), phi),
        phi_west_T=as_field((Mode, M2FDim), phi_west),
        phi_east_T=as_field((Mode, M2FDim), phi_east),
        phi_south_T=as_field((Mode, M2FDim), phi_south),
        phi_north_T=as_field((Mode, M2FDim), phi_north),
    )


def element_connectivities(degree: int, allocator=None) -> dict[str, gtx.Connectivity]:
    """Offset provider: all modes of a point or mode, and all points of a mode, in one element."""
    size = {Mode: (degree + 1) ** 2, QuadPoint: (degree + 1) ** 2, FacePoint: degree + 1}
    return {
        offset.value: gtx.as_connectivity(
            offset.target,
            offset.source,
            np.tile(np.arange(size[offset.source], dtype=np.int32), (size[offset.target[0]], 1)),
            allocator=allocator,
        )
        for offset in (Q2M, F2M, M2Q, M2F, M2M)
    }
