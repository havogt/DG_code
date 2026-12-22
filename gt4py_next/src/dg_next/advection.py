import gt4py.next as gtx
from gt4py.next import neighbor_sum

from dg_next.dimensions import (
    EX,
    EY,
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

ModalField = gtx.Field[[EX, EY, Mode], gtx.float64]
QuadField = gtx.Field[[EX, EY, QuadPoint], gtx.float64]
FaceField = gtx.Field[[EX, EY, FacePoint], gtx.float64]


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
    u_minus: FaceField, u_plus: FaceField, velocity: gtx.float64, wave_speed: gtx.float64
) -> FaceField:
    """Flux in the positive coordinate direction, from the minus to the plus side of a face."""
    return 0.5 * velocity * (u_minus + u_plus) - 0.5 * wave_speed * (u_plus - u_minus)


@gtx.field_operator
def right_hand_side(
    u: ModalField,
    element: ReferenceElement,
    velocity: tuple[gtx.float64, gtx.float64],
    wave_speed: gtx.float64,
    cell_size: tuple[gtx.float64, gtx.float64],
) -> ModalField:
    """
    du/dt = -div(velocity u) in modal coefficients.

    `u` needs one halo element on each side, filled with the neighbour values. The basis is
    orthonormal, so the mass matrix is hx hy / 4 times the identity; dividing by it leaves the
    factors 2 / hx and 2 / hy.
    """
    bx, by = velocity
    hx, hy = cell_size

    u_quad = at_quad_points(u, element.phi)
    u_west = at_face_points(u, element.phi_west)
    u_east = at_face_points(u, element.phi_east)
    u_south = at_face_points(u, element.phi_south)
    u_north = at_face_points(u, element.phi_north)

    flux_east = rusanov(u_east, u_west(EX + 1), bx, wave_speed)
    flux_north = rusanov(u_north, u_south(EY + 1), by, wave_speed)
    flux_west = flux_east(EX - 1)
    flux_south = flux_north(EY - 1)

    volume_x = cell_integral(bx * u_quad, element.dphi_dxi, element.quad_weight)
    volume_y = cell_integral(by * u_quad, element.dphi_deta, element.quad_weight)
    faces_x = face_integral(flux_east, element.phi_east_T, element.face_weight) - face_integral(
        flux_west, element.phi_west_T, element.face_weight
    )
    faces_y = face_integral(flux_north, element.phi_north_T, element.face_weight) - face_integral(
        flux_south, element.phi_south_T, element.face_weight
    )

    return 2.0 / hx * (volume_x - faces_x) + 2.0 / hy * (volume_y - faces_y)


def with_periodic_halo(u: gtx.Field) -> gtx.Field:
    """Add one periodic halo element on each side of `u`, whose elements are numbered from 0."""
    nx = u.domain[EX].value.stop
    ny = u.domain[EY].value.stop
    n_mode = u.domain[Mode].value.stop
    padded = gtx.zeros({EX: (-1, nx + 1), EY: (-1, ny + 1), Mode: (0, n_mode)})
    padded[u.domain] = u
    padded[EX(-1)] = padded[EX(nx - 1)]
    padded[EX(nx)] = padded[EX(0)]
    padded[EY(-1)] = padded[EY(ny - 1)]
    padded[EY(ny)] = padded[EY(0)]
    return padded
