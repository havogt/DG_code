import argparse
import math
import time

import gt4py.next as gtx
import numpy as np
from gt4py.next.program_processors.runners.dace import run_dace_cpu, run_dace_gpu

from dg_next.halo import with_periodic_halo
from dg_next.modal import integral, interpolate, l2_norm
from dg_next.planar_cases import height_bump, vortex
from dg_next.reference_element import element_connectivities, reference_element
from dg_next.runge_kutta import RUNGE_KUTTA, runge_kutta_step
from dg_next.shallow_water import max_wave_speed, right_hand_side

BACKENDS = {"embedded": None, "dace": run_dace_cpu, "dace_gpu": run_dace_gpu}
SECONDS_PER_DAY = 86400.0


def integrate(state, degree, cell_size, gravity, end_time, courant, order, backend):
    """Advance `state` to `end_time`; returns the state, the steps, dt and the wave speed."""
    element = reference_element(degree, allocator=backend)
    connectivities = element_connectivities(degree, allocator=backend)
    operator = right_hand_side.with_backend(backend)
    wave_speed = max_wave_speed(state, element, gravity)
    dt = courant * min(cell_size) / ((degree + 1) * wave_speed)
    steps = math.ceil(end_time / dt)
    dt = end_time / steps

    def tendency(state):
        du_dt = tuple(gtx.zeros(component.domain, allocator=backend) for component in state)
        operator(
            tuple(with_periodic_halo(component, allocator=backend) for component in state),
            element,
            gravity,
            wave_speed,
            cell_size,
            out=du_dt,
            offset_provider=connectivities,
        )
        return du_dt

    for _ in range(steps):
        state = runge_kutta_step(state, dt, RUNGE_KUTTA[order], tendency)
    return state, steps, dt, wave_speed


def interpolate_state(function, degree, cells, cell_size, allocator=None):
    """Modal coefficients of each component of the tuple `function(x, y)`."""
    return tuple(
        interpolate(
            lambda x, y, c=component: function(x, y)[c],
            degree,
            cells,
            cell_size,
            allocator=allocator,
        )
        for component in range(3)
    )


def symmetry_deviation(u, degree):
    """
    Largest difference on level 0 between the modal coefficients of `u` and those of its mirror
    images in x and y and its transpose, on a square grid. The mirror images of mode (m, n) have
    the factors (-1)^m and (-1)^n.
    """
    n_mode = degree + 1
    coefficients = u.asnumpy()[:, :, 0].reshape(*u.asnumpy().shape[:2], n_mode, n_mode)
    sign = (-1.0) ** np.arange(n_mode)
    mirror_x = coefficients[::-1, :] * sign[:, None]
    mirror_y = coefficients[:, ::-1] * sign
    transpose = np.transpose(coefficients, (1, 0, 3, 2))
    return max(np.max(np.abs(coefficients - image)) for image in (mirror_x, mirror_y, transpose))


def vortex_errors(degree, order, cells, end_time, courant, backend):
    """L2 errors of h, hu, hv against the interpolated exact solution, and the steps."""
    gravity = 1.0
    cell_size = (1.0 / cells, 1.0 / cells)
    initial = interpolate_state(
        lambda x, y: vortex(x, y, 0.0, gravity),
        degree,
        (cells, cells),
        cell_size,
        allocator=backend,
    )
    state, steps, _, _ = integrate(
        initial, degree, cell_size, gravity, end_time, courant, order, backend
    )
    exact = interpolate_state(
        lambda x, y: vortex(x, y, end_time, gravity),
        degree,
        (cells, cells),
        cell_size,
        allocator=backend,
    )
    return [l2_norm(u - e, cell_size) for u, e in zip(state, exact, strict=True)], steps


def run_vortex(args):
    print("degree order cells steps error_h error_hu error_hv order_h order_hu order_hv seconds")
    previous_errors = None
    previous_cells = None
    for cells in args.cells:
        start = time.perf_counter()
        errors, steps = vortex_errors(
            args.degree, args.order, cells, args.time, args.courant, BACKENDS[args.backend]
        )
        seconds = time.perf_counter() - start
        orders = ["-", "-", "-"]
        if previous_errors is not None:
            ratio = np.log2(cells / previous_cells)
            orders = [
                f"{np.log2(previous / error) / ratio:.2f}"
                for previous, error in zip(previous_errors, errors, strict=True)
            ]
        print(
            f"{args.degree} {args.order} {cells} {steps} "
            f"{errors[0]:.5e} {errors[1]:.5e} {errors[2]:.5e} "
            f"{orders[0]} {orders[1]} {orders[2]} {seconds:.2f}",
            flush=True,
        )
        previous_errors, previous_cells = errors, cells
    return 0


def run_bump(args):
    gravity = 9.80616
    side = 1e7
    cells = args.cells
    cell_size = (side / cells, side / cells)
    initial = interpolate_state(
        height_bump, args.degree, (cells, cells), cell_size, allocator=BACKENDS[args.backend]
    )
    end_time = args.days * SECONDS_PER_DAY
    state, steps, dt, wave_speed = integrate(
        initial,
        args.degree,
        cell_size,
        gravity,
        end_time,
        args.courant,
        args.order,
        BACKENDS[args.backend],
    )
    h, hu, hv = state
    initial_integral = integral(initial[0], cell_size)
    final_integral = integral(h, cell_size)
    momentum_scale = final_integral * wave_speed
    quadrature_h = h.asnumpy()[:, :, 0] @ reference_element(args.degree).phi.asnumpy().T
    relative_change = (final_integral - initial_integral) / initial_integral
    scaled_hu = integral(hu, cell_size) / momentum_scale
    scaled_hv = integral(hv, cell_size) / momentum_scale
    print(f"steps {steps}")
    print(f"dt {dt:.6e}")
    print(f"wave_speed {wave_speed:.6e}")
    print(f"relative change of the integral of h {relative_change:.3e}")
    print(f"integral of hu / (integral of h * wave speed) {scaled_hu:.3e}")
    print(f"integral of hv / (integral of h * wave speed) {scaled_hv:.3e}")
    print(f"largest asymmetry of a modal coefficient of h {symmetry_deviation(h, args.degree):.3e}")
    print(f"min h at the quadrature points {np.min(quadrature_h):.9e}")
    print(f"max h at the quadrature points {np.max(quadrature_h):.9e}")
    return 0


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("degree", type=int, metavar="DEGREE")
    common.add_argument("order", type=int, choices=RUNGE_KUTTA, metavar="ORDER")
    common.add_argument("--courant", type=float, default=0.1)
    common.add_argument("--backend", choices=BACKENDS, default="embedded")

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="case", required=True)

    vortex_parser = subparsers.add_parser("vortex", parents=[common])
    vortex_parser.add_argument("cells", type=int, nargs="+", metavar="CELLS")
    vortex_parser.add_argument("--time", type=float, default=1.0)

    bump_parser = subparsers.add_parser("bump", parents=[common])
    bump_parser.add_argument("cells", type=int, metavar="CELLS")
    bump_parser.add_argument("--days", type=float, default=1.0)

    args = parser.parse_args()
    if args.case == "vortex":
        return run_vortex(args)
    return run_bump(args)


if __name__ == "__main__":
    raise SystemExit(main())
