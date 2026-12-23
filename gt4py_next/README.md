# Discontinuous Galerkin in gt4py.next

Modal discontinuous Galerkin solver for linear advection and the shallow water equations on a periodic rectangle, written in
[`gt4py.next`](https://github.com/GridTools/gt4py). An element of degree `p` holds the `(p+1)^2` coefficients of an orthonormal
Legendre basis. Fluxes at the faces are Rusanov fluxes, time stepping is explicit Runge-Kutta of order 1 to 4.
Fields have a vertical dimension `EZ` of independent levels, each a copy of the 2D problem with its own state; the scripts use one level.

## Install

With [uv](https://docs.astral.sh/uv/), from this directory:

```
uv sync
```

To run on a GPU with CUDA 13 (or 12), install with `uv sync --extra cuda13` (or `cuda12`) and pass `--backend dace_gpu` to the scripts.

## Tests

```
uv run pytest -k "not dace"
uv run pytest
```

The first command takes seconds. The second one also compiles the operators with dace, which takes a few minutes.
The tests that need a GPU are marked `gpu` and are skipped where cupy finds no device:

```
uv run pytest -m gpu
```

## Convergence

`convergence.py DEGREE ORDER CELLS...` advects `sin(2 pi x) sin(2 pi y)` for one period on `CELLS x CELLS` elements and compares
the L2 error with the results in `../gt4py/linear_advection/convergence_data`. It fails if the relative difference is 5e-5 or more.

```
uv run python convergence.py 1 2 20 40
uv run python convergence.py 1 2 20 40 --backend dace
```

`--initial cosine_bell` advects a cosine bell of radius 0.1 instead, without a comparison. Its second
derivative jumps, so the order of convergence stays below `p+1` for `p >= 2`.

```
uv run python convergence.py 3 4 20 40 80 --initial cosine_bell --backend dace
```

## Shallow water

`shallow_water.py vortex DEGREE ORDER CELLS...` carries a balanced vortex, an exact solution, through the periodic unit square and prints the
L2 errors of h, hu and hv and their order. `shallow_water.py bump DEGREE ORDER CELLS` lets a Gaussian height bump on a square of 1e7 m spread for
one day and prints how well it conserves mass and momentum and keeps the symmetry of h.

```
uv run python shallow_water.py vortex 1 2 20 40 80 --backend dace
uv run python shallow_water.py bump 3 4 40 --backend dace
```

## Shallow water on the sphere

`sphere.py CASE DEGREE NLON NLAT --dt SECONDS --days DAYS` integrates a test case of Williamson et al. (1992) on `NLON x NLAT` elements in
longitude and latitude with the fourth-order Runge-Kutta method: `steady_zonal_flow` (case 2) or `rossby_haurwitz_wave` (case 6). `--dt` is
shortened where needed to end exactly after `DAYS`. At the start and after every eighth of the run it prints the relative change of the total
mass and energy and the extrema of h, and at the end, for the steady flow, the relative L2 error of h. The elements next to the poles are narrow
and limit the time step. `--output FILE.npz` writes the final state and the mass and energy series.

```
uv run python sphere.py steady_zonal_flow 2 10 10 --dt 120 --days 2
uv run python sphere.py rossby_haurwitz_wave 3 40 20 --dt 3 --days 8 --backend dace --output wave.npz
```
