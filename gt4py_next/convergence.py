import argparse
import time
from pathlib import Path

import gt4py.next as gtx
import numpy as np
from gt4py.next.program_processors.runners.dace import run_dace_cpu

from dg_next.advection import right_hand_side
from dg_next.halo import with_periodic_halo
from dg_next.modal import interpolate, l2_norm
from dg_next.reference_element import element_connectivities, reference_element
from dg_next.runge_kutta import RUNGE_KUTTA, runge_kutta_step

COURANT = 0.01
BACKENDS = {"embedded": None, "dace": run_dace_cpu}


def advection_error(degree, order, cells, backend):
    """L2 difference to the initial modal coefficients after one period, and the number of steps."""
    h = 1.0 / cells
    dt = COURANT * h / (degree + 1)
    steps = round(1.0 / dt)
    cell_size = (h, h)
    element = reference_element(degree)
    connectivities = element_connectivities(degree)
    operator = right_hand_side.with_backend(backend)
    initial = interpolate(
        lambda x, y: np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y),
        degree,
        (cells, cells),
        cell_size,
    )

    def tendency(u):
        du_dt = gtx.zeros(u.domain)
        operator(
            with_periodic_halo(u),
            element,
            (1.0, 1.0),
            1.0,
            cell_size,
            out=du_dt,
            offset_provider=connectivities,
        )
        return du_dt

    u = initial
    for _ in range(steps):
        u = runge_kutta_step(u, dt, RUNGE_KUTTA[order], tendency)
    return l2_norm(u - initial, cell_size), steps


def reference_error(degree, order, cells):
    n = degree + 1
    directory = Path(__file__).resolve().parent.parent / "gt4py/linear_advection/convergence_data"
    if order != n:
        directory /= f"rank{n}"
    data = np.loadtxt(directory / f"space_{n}_time_{order}.csv", skiprows=1)
    return data[data[:, 0] == cells, 2][0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("degree", type=int, metavar="DEGREE")
    parser.add_argument("order", type=int, choices=RUNGE_KUTTA, metavar="ORDER")
    parser.add_argument("cells", type=int, nargs="+", metavar="CELLS")
    parser.add_argument("--backend", choices=BACKENDS, default="embedded")
    args = parser.parse_args()

    failed = False
    print("degree order cells steps error reference relative_difference seconds")
    for cells in args.cells:
        reference = reference_error(args.degree, args.order, cells)
        start = time.perf_counter()
        error, steps = advection_error(args.degree, args.order, cells, BACKENDS[args.backend])
        seconds = time.perf_counter() - start
        difference = abs(error - reference) / reference
        failed = failed or difference >= 5e-5
        print(
            f"{args.degree} {args.order} {cells} {steps} "
            f"{error:.5e} {reference:.5e} {difference:.1e} {seconds:.2f}",
            flush=True,
        )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
