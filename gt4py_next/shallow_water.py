import argparse
import math
import time

import gt4py.next as gtx
import numpy as np
from gt4py.next.program_processors.runners.dace import run_dace_cpu

from dg_next.dimensions import Mode
from dg_next.halo import with_periodic_halo
from dg_next.modal import interpolate, l2_norm
from dg_next.planar_cases import height_bump, vortex
from dg_next.reference_element import element_connectivities, reference_element
from dg_next.runge_kutta import RUNGE_KUTTA, runge_kutta_step
from dg_next.shallow_water import max_wave_speed, right_hand_side

BACKENDS = {"embedded": None, "dace": run_dace_cpu}
SECONDS_PER_DAY = 86400.0


def integrate(state, cell_size, gravity, end_time, courant, order, backend):
    """Advance `state` to `end_time`; returns the state, the steps, dt and the wave speed."""
    degree = round(np.sqrt(state[0].domain[Mode].value.stop)) - 1
    element = reference_element(degree)
    connectivities = element_connectivities(degree)
    operator = right_hand_side.with_backend(backend)
    wave_speed = max_wave_speed(state, element, gravity)
    dt = courant * min(cell_size) / ((degree + 1) * wave_speed)
    steps = math.ceil(end_time / dt)
    dt = end_time / steps

    def tendency(state):
        du_dt = tuple(gtx.zeros(component.domain) for component in state)
        operator(
            tuple(with_periodic_halo(component) for component in state),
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


def interpolate_state(function, degree, cells, cell_size):
    """Modal coefficients of each component of the tuple `function(x, y)`."""
    return tuple(
        interpolate(lambda x, y, c=component: function(x, y)[c], degree, cells, cell_size)
        for component in range(3)
    )


def integral(u, cell_size):
    """Integral of a modal field; mode 0 is 2 times the element mean."""
    hx, hy = cell_size
    return float(np.sum(u.asnumpy()[..., 0]) * hx * hy / 2.0)


def symmetry_deviation(h, degree):
    """
    Largest deviation of the modal coefficients of `h` from the mirror in x (ex reversed,
    mode m times (-1)^m), the mirror in y (ey reversed, mode n times (-1)^n) and the
    transpose (ex with ey, m with n), over the largest coefficient of h - 1000.
    """
    coefficients = h.asnumpy()
    nx, ny, n_mode = coefficients.shape
    modes = np.arange(n_mode)
    mirror_x = coefficients[::-1, :, :] * np.where(modes // (degree + 1) % 2, -1.0, 1.0)
    mirror_y = coefficients[:, ::-1, :] * np.where(modes % (degree + 1) % 2, -1.0, 1.0)
    swapped = np.transpose(coefficients.reshape(nx, ny, degree + 1, degree + 1), (1, 0, 3, 2))
    transpose = swapped.reshape(ny, nx, n_mode)
    perturbation = coefficients.copy()
    perturbation[..., 0] -= 2000.0
    return max(
        np.max(np.abs(coefficients - mirror_x)),
        np.max(np.abs(coefficients - mirror_y)),
        np.max(np.abs(coefficients - transpose)),
    ) / np.max(np.abs(perturbation))


def vortex_errors(degree, order, cells, end_time, courant, backend):
    """L2 errors of h, hu, hv against the exact solution at `end_time`, and the steps."""
    gravity = 1.0
    cell_size = (1.0 / cells, 1.0 / cells)
    initial = interpolate_state(
        lambda x, y: vortex(x, y, 0.0, gravity), degree, (cells, cells), cell_size
    )
    state, steps, _, _ = integrate(initial, cell_size, gravity, end_time, courant, order, backend)
    exact = interpolate_state(
        lambda x, y: vortex(x, y, end_time, gravity), degree, (cells, cells), cell_size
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
    initial = interpolate_state(height_bump, args.degree, (cells, cells), cell_size)
    end_time = args.days * SECONDS_PER_DAY
    state, steps, dt, wave_speed = integrate(
        initial, cell_size, gravity, end_time, args.courant, args.order, BACKENDS[args.backend]
    )
    h, hu, hv = state
    initial_integral = integral(initial[0], cell_size)
    final_integral = integral(h, cell_size)
    momentum_scale = final_integral * wave_speed
    quadrature_h = h.asnumpy() @ reference_element(args.degree).phi.asnumpy().T
    relative_change = (final_integral - initial_integral) / initial_integral
    relative_hu = integral(hu, cell_size) / momentum_scale
    relative_hv = integral(hv, cell_size) / momentum_scale
    print(f"steps {steps}")
    print(f"dt {dt:.6e}")
    print(f"wave_speed {wave_speed:.6e}")
    print(f"relative change of the integral of h {relative_change:.3e}")
    print(f"integral of hu over the integral of h times the wave speed {relative_hu:.3e}")
    print(f"integral of hv over the integral of h times the wave speed {relative_hv:.3e}")
    print(
        f"largest deviation of h from its mirror in x, in y and its transpose "
        f"over the largest |h - 1000| {symmetry_deviation(h, args.degree):.3e}"
    )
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
