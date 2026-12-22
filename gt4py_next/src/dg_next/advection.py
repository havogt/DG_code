import gt4py.next as gtx

from dg_next.dimensions import EX, EY
from dg_next.operators import (
    ModalField,
    at_face_points,
    at_quad_points,
    minus_divergence,
    rusanov,
)
from dg_next.reference_element import ReferenceElement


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

    u_quad = at_quad_points(u, element.phi)
    u_west = at_face_points(u, element.phi_west)
    u_east = at_face_points(u, element.phi_east)
    u_south = at_face_points(u, element.phi_south)
    u_north = at_face_points(u, element.phi_north)

    u_east_plus = u_west(EX + 1)
    u_north_plus = u_south(EY + 1)
    flux_east = rusanov(bx * u_east, bx * u_east_plus, u_east, u_east_plus, wave_speed)
    flux_north = rusanov(by * u_north, by * u_north_plus, u_north, u_north_plus, wave_speed)

    return minus_divergence(bx * u_quad, by * u_quad, flux_east, flux_north, element, cell_size)
