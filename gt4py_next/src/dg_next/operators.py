import gt4py.next as gtx
from gt4py.next import neighbor_sum

from dg_next.dimensions import (
    EX,
    EY,
    EZ,
    F2M,
    M2F,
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
from dg_next.reference_element import ReferenceElement

ModalField = gtx.Field[[EX, EY, EZ, Mode], gtx.float64]
QuadField = gtx.Field[[EX, EY, EZ, QuadPoint], gtx.float64]
FaceField = gtx.Field[[EX, EY, EZ, FacePoint], gtx.float64]


@gtx.field_operator
def at_quad_points(u: ModalField, phi: gtx.Field[[QuadPoint, Q2MDim], gtx.float64]) -> QuadField:
    """sum_j phi_j(q) u_j"""
    return neighbor_sum(phi * u(Q2M), axis=Q2MDim)


@gtx.field_operator
def at_face_points(u: ModalField, phi: gtx.Field[[FacePoint, F2MDim], gtx.float64]) -> FaceField:
    """sum_j phi_j(k) u_j, at the points k of a face"""
    return neighbor_sum(phi * u(F2M), axis=F2MDim)


@gtx.field_operator
def cell_integral(
    f: QuadField,
    test: gtx.Field[[Mode, M2QDim], gtx.float64],
    weight: gtx.Field[[QuadPoint], gtx.float64],
) -> ModalField:
    """sum_q w_q test_i(q) f(q)"""
    return neighbor_sum(test * (weight * f)(M2Q), axis=M2QDim)


@gtx.field_operator
def face_integral(
    f: FaceField,
    test: gtx.Field[[Mode, M2FDim], gtx.float64],
    weight: gtx.Field[[FacePoint], gtx.float64],
) -> ModalField:
    """sum_k w_k test_i(k) f(k), over the points k of a face"""
    return neighbor_sum(test * (weight * f)(M2F), axis=M2FDim)


@gtx.field_operator
def rusanov(
    f_minus: FaceField,
    f_plus: FaceField,
    u_minus: FaceField,
    u_plus: FaceField,
    wave_speed: gtx.float64,
) -> FaceField:
    """Flux in the positive coordinate direction, from the minus to the plus side of a face."""
    return 0.5 * (f_minus + f_plus) - 0.5 * wave_speed * (u_plus - u_minus)


@gtx.field_operator
def minus_divergence(
    flux_x: QuadField,
    flux_y: QuadField,
    flux_east: FaceField,
    flux_north: FaceField,
    element: ReferenceElement,
    cell_size: tuple[gtx.float64, gtx.float64],
) -> ModalField:
    """
    Weak form of -div(flux), tested with every basis function and divided by hx hy / 4,
    a quarter of the element area. `flux_east` and `flux_north` are the numerical fluxes in the
    positive coordinate direction, one per face.
    """
    hx, hy = cell_size
    flux_west = flux_east(EX - 1)
    flux_south = flux_north(EY - 1)

    volume_x = cell_integral(flux_x, element.dphi_dxi, element.quad_weight)
    volume_y = cell_integral(flux_y, element.dphi_deta, element.quad_weight)
    faces_x = face_integral(flux_east, element.phi_east_T, element.face_weight) - face_integral(
        flux_west, element.phi_west_T, element.face_weight
    )
    faces_y = face_integral(flux_north, element.phi_north_T, element.face_weight) - face_integral(
        flux_south, element.phi_south_T, element.face_weight
    )

    return 2.0 / hx * (volume_x - faces_x) + 2.0 / hy * (volume_y - faces_y)
