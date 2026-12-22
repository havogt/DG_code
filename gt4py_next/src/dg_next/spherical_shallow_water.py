import gt4py.next as gtx
from gt4py.next import neighbor_sum

from dg_next.dimensions import EY, M2M, M2MDim, Mode, QuadPoint
from dg_next.operators import ModalField, QuadField, cell_integral
from dg_next.reference_element import ReferenceElement
from dg_next.shallow_water import (
    FaceState,
    ModalState,
    QuadState,
    fluxes_at_quad_points,
    numerical_fluxes,
    state_at_quad_points,
    state_minus_divergence,
)
from dg_next.spherical_geometry import SphericalGeometry


@gtx.field_operator
def apply_inverse_mass(
    r: ModalField, inverse_mass: gtx.Field[[EY, Mode, M2MDim], gtx.float64]
) -> ModalField:
    """sum_j (M^-1)_ij r_j, M_ij = sum_q w_q phi_i(q) phi_j(q) cos(theta_q) of the row"""
    return neighbor_sum(inverse_mass * r(M2M), axis=M2MDim)


@gtx.field_operator
def quad_state_times(
    state: QuadState, factor: gtx.Field[[EY, QuadPoint], gtx.float64]
) -> QuadState:
    """(h, hu, hv) factor(q), one factor per row and quadrature point"""
    h, hu, hv = state
    return h * factor, hu * factor, hv * factor


@gtx.field_operator
def face_state_times(state: FaceState, factor: gtx.Field[[EY], gtx.float64]) -> FaceState:
    """(h, hu, hv) factor, one factor per row"""
    h, hu, hv = state
    return h * factor, hu * factor, hv * factor


@gtx.field_operator
def sources_at_quad_points(
    state: QuadState,
    geometry: SphericalGeometry,
    radius: gtx.float64,
    rotation: gtx.float64,
    gravity: gtx.float64,
) -> tuple[QuadField, QuadField]:
    """
    Sources of hu and hv of the equation with cos(theta) under the time derivative,
    with u = hu / h and f = 2 rotation sin(theta):
    (f cos(theta) + u sin(theta) / radius) hv and
    -(f cos(theta) + u sin(theta) / radius) hu - gravity h^2 sin(theta) / (2 radius).
    """
    h, hu, hv = state
    u = hu / h
    sin_theta = geometry.sin_quad
    cos_theta = geometry.cos_quad
    coriolis_metric = 2.0 * rotation * sin_theta * cos_theta + u * sin_theta / radius
    return (
        coriolis_metric * hv,
        -coriolis_metric * hu - gravity * h * h * sin_theta / (2.0 * radius),
    )


@gtx.field_operator
def right_hand_side(
    state: ModalState,
    element: ReferenceElement,
    geometry: SphericalGeometry,
    radius: gtx.float64,
    rotation: gtx.float64,
    gravity: gtx.float64,
    wave_speed: gtx.float64,
    cell_size: tuple[gtx.float64, gtx.float64],
) -> ModalState:
    """
    d(h, hu, hv)/dt of the spherical shallow water equations in longitude and latitude,
    with cos(theta) under the time derivative: the latitude fluxes, the fluxes over the
    north faces and the mass matrix carry a factor cos(theta). `cell_size` is
    (radius dlongitude, radius dlatitude).

    Every component needs one halo element on each side. The halo elements beyond the
    poles must hold a finite depth other than zero: their face fluxes are computed
    before cos(theta) drops them.
    """
    state_quad = state_at_quad_points(state, element.phi)
    flux_x, flux_y = fluxes_at_quad_points(state_quad, gravity)
    flux_y = quad_state_times(flux_y, geometry.cos_quad)

    flux_east, flux_north = numerical_fluxes(state, element, gravity, wave_speed)
    flux_north = face_state_times(flux_north, geometry.cos_north)

    h, hu, hv = state_minus_divergence(flux_x, flux_y, flux_east, flux_north, element, cell_size)
    source_hu, source_hv = sources_at_quad_points(state_quad, geometry, radius, rotation, gravity)
    hu = hu + cell_integral(source_hu, element.phi_T, element.quad_weight)
    hv = hv + cell_integral(source_hv, element.phi_T, element.quad_weight)
    return (
        apply_inverse_mass(h, geometry.inverse_mass),
        apply_inverse_mass(hu, geometry.inverse_mass),
        apply_inverse_mass(hv, geometry.inverse_mass),
    )
