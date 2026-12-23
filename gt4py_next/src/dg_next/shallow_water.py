import gt4py.next as gtx
import numpy as np

from dg_next.dimensions import EX, EY, F2MDim, FacePoint, Q2MDim, QuadPoint
from dg_next.operators import (
    FaceField,
    ModalField,
    QuadField,
    at_face_points,
    at_quad_points,
    minus_divergence,
    rusanov,
)
from dg_next.reference_element import ReferenceElement

ModalState = tuple[ModalField, ModalField, ModalField]
QuadState = tuple[QuadField, QuadField, QuadField]
FaceState = tuple[FaceField, FaceField, FaceField]


@gtx.field_operator
def state_at_quad_points(
    state: ModalState, phi: gtx.Field[[QuadPoint, Q2MDim], gtx.float64]
) -> QuadState:
    """h(q), hu(q), hv(q) = sum_j phi_j(q) (h_j, hu_j, hv_j)"""
    h, hu, hv = state
    return at_quad_points(h, phi), at_quad_points(hu, phi), at_quad_points(hv, phi)


@gtx.field_operator
def state_at_face_points(
    state: ModalState, phi: gtx.Field[[FacePoint, F2MDim], gtx.float64]
) -> FaceState:
    """h(k), hu(k), hv(k) = sum_j phi_j(k) (h_j, hu_j, hv_j), at the points k of a face"""
    h, hu, hv = state
    return at_face_points(h, phi), at_face_points(hu, phi), at_face_points(hv, phi)


@gtx.field_operator
def fluxes_at_quad_points(state: QuadState, gravity: gtx.float64) -> tuple[QuadState, QuadState]:
    """
    x flux (hu, hu u + g h^2 / 2, hv u) and y flux (hv, hu v, hv v + g h^2 / 2),
    with u = hu / h and v = hv / h
    """
    h, hu, hv = state
    u = hu / h
    v = hv / h
    pressure = 0.5 * gravity * h * h
    flux_x = hu, hu * u + pressure, hv * u
    flux_y = hv, hu * v, hv * v + pressure
    return flux_x, flux_y


@gtx.field_operator
def fluxes_at_face_points(state: FaceState, gravity: gtx.float64) -> tuple[FaceState, FaceState]:
    """
    x flux (hu, hu u + g h^2 / 2, hv u) and y flux (hv, hu v, hv v + g h^2 / 2),
    with u = hu / h and v = hv / h
    """
    h, hu, hv = state
    u = hu / h
    v = hv / h
    pressure = 0.5 * gravity * h * h
    flux_x = hu, hu * u + pressure, hv * u
    flux_y = hv, hu * v, hv * v + pressure
    return flux_x, flux_y


@gtx.field_operator
def state_rusanov(
    f_minus: FaceState,
    f_plus: FaceState,
    u_minus: FaceState,
    u_plus: FaceState,
    wave_speed: gtx.float64,
) -> FaceState:
    """Rusanov flux 0.5 (f_minus + f_plus) - 0.5 wave_speed (u_plus - u_minus)"""
    flux_h_minus, flux_hu_minus, flux_hv_minus = f_minus
    flux_h_plus, flux_hu_plus, flux_hv_plus = f_plus
    h_minus, hu_minus, hv_minus = u_minus
    h_plus, hu_plus, hv_plus = u_plus
    return (
        rusanov(flux_h_minus, flux_h_plus, h_minus, h_plus, wave_speed),
        rusanov(flux_hu_minus, flux_hu_plus, hu_minus, hu_plus, wave_speed),
        rusanov(flux_hv_minus, flux_hv_plus, hv_minus, hv_plus, wave_speed),
    )


@gtx.field_operator
def numerical_fluxes(
    state: ModalState,
    element: ReferenceElement,
    gravity: gtx.float64,
    wave_speed: gtx.float64,
) -> tuple[FaceState, FaceState]:
    """Rusanov fluxes on the east and north faces, in the positive coordinate directions."""
    east_minus = state_at_face_points(state, element.phi_east)
    h_west, hu_west, hv_west = state_at_face_points(state, element.phi_west)
    east_plus = h_west(EX + 1), hu_west(EX + 1), hv_west(EX + 1)

    north_minus = state_at_face_points(state, element.phi_north)
    h_south, hu_south, hv_south = state_at_face_points(state, element.phi_south)
    north_plus = h_south(EY + 1), hu_south(EY + 1), hv_south(EY + 1)

    flux_x_minus, _ = fluxes_at_face_points(east_minus, gravity)
    flux_x_plus, _ = fluxes_at_face_points(east_plus, gravity)
    _, flux_y_minus = fluxes_at_face_points(north_minus, gravity)
    _, flux_y_plus = fluxes_at_face_points(north_plus, gravity)

    flux_east = state_rusanov(flux_x_minus, flux_x_plus, east_minus, east_plus, wave_speed)
    flux_north = state_rusanov(flux_y_minus, flux_y_plus, north_minus, north_plus, wave_speed)
    return flux_east, flux_north


@gtx.field_operator
def state_minus_divergence(
    flux_x: QuadState,
    flux_y: QuadState,
    flux_east: FaceState,
    flux_north: FaceState,
    element: ReferenceElement,
    cell_size: tuple[gtx.float64, gtx.float64],
) -> ModalState:
    """Weak form of -div(flux) for each component."""
    h_x, hu_x, hv_x = flux_x
    h_y, hu_y, hv_y = flux_y
    h_east, hu_east, hv_east = flux_east
    h_north, hu_north, hv_north = flux_north
    return (
        minus_divergence(h_x, h_y, h_east, h_north, element, cell_size),
        minus_divergence(hu_x, hu_y, hu_east, hu_north, element, cell_size),
        minus_divergence(hv_x, hv_y, hv_east, hv_north, element, cell_size),
    )


@gtx.field_operator
def right_hand_side(
    state: ModalState,
    element: ReferenceElement,
    gravity: gtx.float64,
    wave_speed: gtx.float64,
    cell_size: tuple[gtx.float64, gtx.float64],
) -> ModalState:
    """
    d(h, hu, hv)/dt = -div(fluxes).

    Every component needs one halo element on each side.
    """
    state_quad = state_at_quad_points(state, element.phi)
    flux_x, flux_y = fluxes_at_quad_points(state_quad, gravity)
    flux_east, flux_north = numerical_fluxes(state, element, gravity, wave_speed)
    return state_minus_divergence(flux_x, flux_y, flux_east, flux_north, element, cell_size)


def max_wave_speed(state: ModalState, element: ReferenceElement, gravity: float) -> float:
    """max over the levels and quadrature points of sqrt(gravity h) + hypot(hu, hv) / h."""
    h, hu, hv = (
        np.einsum("xymk,qm->xyqk", component.asnumpy(), element.phi.asnumpy())
        for component in state
    )
    return float(np.max(np.sqrt(gravity * h) + np.hypot(hu, hv) / h))
