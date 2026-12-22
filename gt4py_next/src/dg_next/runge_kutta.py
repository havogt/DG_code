from typing import NamedTuple


class ButcherTable(NamedTuple):
    """Coefficients of an explicit Runge-Kutta method; `a[i][j]` is given for `j < i` only."""

    a: tuple[tuple[float, ...], ...]
    b: tuple[float, ...]


RUNGE_KUTTA: dict[int, ButcherTable] = {
    1: ButcherTable(
        a=((),),
        b=(1.0,),
    ),
    2: ButcherTable(
        a=(
            (),
            (1.0,),
        ),
        b=(1.0 / 2.0, 1.0 / 2.0),
    ),
    3: ButcherTable(
        a=(
            (),
            (1.0,),
            (1.0 / 4.0, 1.0 / 4.0),
        ),
        b=(1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0),
    ),
    4: ButcherTable(
        a=(
            (),
            (1.0 / 2.0,),
            (0.0, 1.0 / 2.0),
            (0.0, 0.0, 1.0),
        ),
        b=(1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
    ),
}


def runge_kutta_step(u, dt: float, table: ButcherTable, tendency):
    """Advance `u` by `dt`, where `tendency(u)` returns `du/dt` on the same domain."""
    k = []
    for a_i in table.a:
        increment = sum(a_ij * k_j for a_ij, k_j in zip(a_i, k, strict=True))
        k.append(tendency(u + dt * increment))
    return u + dt * sum(b_j * k_j for b_j, k_j in zip(table.b, k, strict=True))
