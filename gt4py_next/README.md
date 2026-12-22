# Discontinuous Galerkin in gt4py.next

Modal discontinuous Galerkin solver for linear advection and the shallow water equations on a periodic rectangle, written in
[`gt4py.next`](https://github.com/GridTools/gt4py). An element of degree `p` holds the `(p+1)^2` coefficients of an orthonormal
Legendre basis. Fluxes at the faces are Rusanov fluxes, time stepping is explicit Runge-Kutta of order 1 to 4.

## Install

With [uv](https://docs.astral.sh/uv/), from this directory:

```
uv sync
```

## Tests

```
uv run pytest -k "not dace"
uv run pytest
```

The first command takes seconds. The second one also compiles the operators with dace, which takes a few minutes.

## Convergence

`convergence.py DEGREE ORDER CELLS...` advects `sin(2 pi x) sin(2 pi y)` for one period on `CELLS x CELLS` elements and compares
the L2 error with the results in `../gt4py/linear_advection/convergence_data`. It fails if the relative difference is 5e-5 or more.

```
uv run python convergence.py 1 2 20 40
uv run python convergence.py 1 2 20 40 --backend dace
```

## Shallow water on the sphere

`sphere.py {steady_zonal_flow,rossby_haurwitz_wave} DEGREE NLON NLAT --dt SECONDS --days DAYS
[--backend {embedded,dace}] [--output FILE.npz]` integrates Williamson et al. (1992) test case 2
(a steady zonal flow) or 6 (a Rossby-Haurwitz wave of number 4) with RK4 on `NLON x NLAT` elements of
the given degree. The number of steps is `ceil(T / dt)` and `dt` is reduced to fit. Every eighth of
the run it reports the time, the change of the total mass and energy, and the extrema of h, and it
stops if h is not finite. At the end it prints the relative L2 error of h against the exact steady
solution (for the steady zonal flow only) and the seconds per step. `--output` writes the modal
state, the degree, and the times in hours, mass and energy of the report lines.

```
uv run python sphere.py steady_zonal_flow 4 32 16 --dt 300 --days 5
uv run python sphere.py rossby_haurwitz_wave 4 32 16 --dt 300 --days 10 --output wave.npz
```
