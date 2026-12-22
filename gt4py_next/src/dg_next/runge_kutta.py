from typing import NamedTuple

from gt4py.next.utils import tree_map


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
    """
    Advance `u` by `dt`, where `tendency(u)` returns `du/dt` on the same domain.

    `u` is a field or a tuple of fields.
    """

    def advance(weights, k):
        """u + dt sum_j weights_j k_j"""
        return tree_map(
            lambda u_n, *k_n: (
                u_n + dt * sum(w_j * k_j for w_j, k_j in zip(weights, k_n, strict=True))
            )
        )(u, *k)

    k = []
    for a_i in table.a:
        k.append(tendency(advance(a_i, k)))
    return advance(table.b, k)
