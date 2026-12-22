import argparse
import math
import time
from pathlib import Path

import gt4py.next as gtx
import numpy as np
from gt4py.next.program_processors.runners.dace import run_dace_cpu
from numpy.polynomial import legendre

from dg_next.halo import with_periodic_halo
from dg_next.modal import interpolate
from dg_next.reference_element import (
    ReferenceElement,
    element_connectivities,
    normalized_legendre,
    reference_element,
)
from dg_next.runge_kutta import RUNGE_KUTTA, runge_kutta_step
from dg_next.spherical_geometry import SphericalGeometry, spherical_geometry
from dg_next.spherical_shallow_water import right_hand_side
from dg_next.williamson import (
    EARTH_RADIUS,
    EARTH_ROTATION,
    GRAVITY,
    rossby_haurwitz_wave,
    steady_zonal_flow,
)

BACKENDS = {"embedded": None, "dace": run_dace_cpu}
CASES = {"steady_zonal_flow": steady_zonal_flow, "rossby_haurwitz_wave": rossby_haurwitz_wave}


def initial_state(case, degree, nlon, nlat):
    """
    Modal (h, hu, hv) of the initial condition on the elements in longitude and latitude,
    whose element (0, 0) starts at (0, -pi/2): the conserved variables are interpolated,
    not the velocity.
    """

    def interpolate_component(index):
        def conserved(longitude, latitude):
            h, u, v = case(longitude, latitude)
            return (h, h * u, h * v)[index]

        return interpolate(
            conserved,
            degree,
            (nlon, nlat),
            (2.0 * np.pi / nlon, np.pi / nlat),
            (0.0, -np.pi / 2),
        )

    return tuple(interpolate_component(index) for index in range(3))


def wave_speed(case, degree, nlon, nlat):
    """Maximum of sqrt(g h) + sqrt(u^2 + v^2) over the interpolation points of all elements."""
    n = degree + 1
    points = np.linspace(-1.0, 1.0, n)
    longitude = 2.0 * np.pi / nlon * (np.arange(nlon)[:, None] + (points + 1.0) / 2.0)
    latitude = np.pi / nlat * (np.arange(nlat)[:, None] + (points + 1.0) / 2.0) - np.pi / 2
    h, u, v = case(longitude.ravel()[:, None], latitude.ravel()[None, :])
    return float(np.max(np.sqrt(GRAVITY * h) + np.sqrt(u**2 + v**2)))


def diagnostics(state, element: ReferenceElement, geometry: SphericalGeometry):
    """
    (mass, energy, min h, max h), where mass is the sum of w cos(theta) h and energy the sum
    of w cos(theta) ((hu^2 + hv^2) / h + g h^2) / 2 over the Gauss points of all elements.
    """
    h, hu, hv = (component.asnumpy() for component in state)
    phi = element.phi.asnumpy()
    weight = geometry.cos_quad.asnumpy() * element.quad_weight.asnumpy()
    h_q = np.einsum("xym,qm->xyq", h, phi)
    hu_q = np.einsum("xym,qm->xyq", hu, phi)
    hv_q = np.einsum("xym,qm->xyq", hv, phi)
    mass = np.einsum("xyq,yq->", h_q, weight)
    kinetic_and_pressure = (hu_q**2 + hv_q**2) / h_q + GRAVITY * h_q**2
    energy = np.einsum("xyq,yq->", kinetic_and_pressure, weight) / 2.0
    return mass, energy, float(h_q.min()), float(h_q.max())


def relative_l2_error(h, case, degree, nlon, nlat):
    """
    sqrt(sum w cos (h - h_exact)^2 / sum w cos h_exact^2) against the exact depth of `case`,
    with degree + 4 Gauss points per direction.
    """
    n = degree + 4
    nodes, weights_1d = legendre.leggauss(n)
    values = normalized_legendre(nodes, degree)
    phi = np.kron(values, values)
    weight = np.kron(weights_1d, weights_1d)
    xi = np.repeat(nodes, n)
    eta = np.tile(nodes, n)
    longitude = 2.0 * np.pi / nlon * (np.arange(nlon)[:, None] + (xi[None, :] + 1.0) / 2.0)
    latitude = np.pi / nlat * (np.arange(nlat)[:, None] + (eta[None, :] + 1.0) / 2.0) - np.pi / 2
    h_exact = case(longitude[:, None, :], latitude[None, :, :])[0]
    h_quadrature = np.einsum("xym,mp->xyp", h.asnumpy(), phi)
    weighted = weight * np.cos(latitude)
    difference = h_quadrature - h_exact
    return float(
        np.sqrt(
            np.einsum("xyp,yp->", difference**2, weighted)
            / np.einsum("xyp,yp->", h_exact**2, weighted)
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("degree", type=int, metavar="DEGREE")
    parser.add_argument("nlon", type=int, metavar="NLON")
    parser.add_argument("nlat", type=int, metavar="NLAT")
    parser.add_argument("--dt", type=float, metavar="SECONDS", required=True)
    parser.add_argument("--days", type=float, metavar="DAYS", required=True)
    parser.add_argument("--backend", choices=BACKENDS, default="embedded")
    parser.add_argument("--output", type=Path, metavar="FILE.npz")
    args = parser.parse_args()

    case = CASES[args.case]
    element = reference_element(args.degree)
    geometry = spherical_geometry(args.degree, args.nlat)
    cell_size = (EARTH_RADIUS * 2.0 * np.pi / args.nlon, EARTH_RADIUS * np.pi / args.nlat)
    operator = right_hand_side.with_backend(BACKENDS[args.backend])
    state = initial_state(case, args.degree, args.nlon, args.nlat)
    speed = wave_speed(case, args.degree, args.nlon, args.nlat)

    def tendency(state):
        du_dt = tuple(gtx.zeros(component.domain) for component in state)
        operator(
            tuple(with_periodic_halo(component) for component in state),
            element,
            geometry,
            EARTH_RADIUS,
            EARTH_ROTATION,
            GRAVITY,
            speed,
            cell_size,
            out=du_dt,
            offset_provider=element_connectivities(args.degree),
        )
        return du_dt

    total_time = args.days * 86400.0
    steps = math.ceil(total_time / args.dt)
    dt = total_time / steps
    report_steps = sorted({round(k * steps / 8) for k in range(9)})

    print("hours relative_mass_change relative_energy_change min_h max_h")
    series = []
    reference = None
    seconds = 0.0
    for step in range(steps + 1):
        if step in report_steps:
            mass, energy, min_h, max_h = diagnostics(state, element, geometry)
            if not np.isfinite(min_h) or not np.isfinite(max_h):
                raise SystemExit(f"h is not finite at {step * dt / 3600.0:.3f} hours")
            if reference is None:
                reference = mass, energy
            hours = step * dt / 3600.0
            print(
                f"{hours:8.3f} {(mass - reference[0]) / reference[0]:9.3e} "
                f"{(energy - reference[1]) / reference[1]:9.3e} {min_h:9.4f} {max_h:9.4f}",
                flush=True,
            )
            series.append((hours, mass, energy))
        if step < steps:
            start = time.perf_counter()
            state = runge_kutta_step(state, dt, RUNGE_KUTTA[4], tendency)
            if step > 0:
                seconds += time.perf_counter() - start

    summary = f"{args.case} {args.degree} {args.nlon} {args.nlat} {dt:g} {steps}"
    if args.case == "steady_zonal_flow":
        summary += f" {relative_l2_error(state[0], case, args.degree, args.nlon, args.nlat):.5e}"
    summary += f" {seconds / (steps - 1):.3f}"
    print(summary)

    if args.output:
        np.savez(
            args.output,
            state=np.stack([component.asnumpy() for component in state]),
            degree=args.degree,
            times=[entry[0] for entry in series],
            mass=[entry[1] for entry in series],
            energy=[entry[2] for entry in series],
        )


if __name__ == "__main__":
    raise SystemExit(main())
