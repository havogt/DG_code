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

## Shallow water

`shallow_water.py vortex DEGREE ORDER CELLS...` carries a balanced vortex, an exact solution, through the periodic unit square and prints the
L2 errors of h, hu and hv and their order. `shallow_water.py bump DEGREE ORDER CELLS` lets a Gaussian height bump on a square of 1e7 m spread for
one day and prints how well it conserves mass and momentum and keeps the symmetry of h.

```
uv run python shallow_water.py vortex 1 2 20 40 80 --backend dace
uv run python shallow_water.py bump 3 4 40 --backend dace
```
