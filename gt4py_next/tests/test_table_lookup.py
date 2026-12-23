import gt4py.next as gtx
import numpy as np
from backends import on_all_backends
from gt4py.next import neighbor_sum

from dg_next.dimensions import EX, EY, Mode

Point = gtx.Dimension("Point")
P2MDim = gtx.Dimension("P2M", kind=gtx.DimensionKind.LOCAL)
P2M = gtx.FieldOffset("P2M", source=Mode, target=(Point, P2MDim))


@gtx.field_operator
def table_lookup(
    table: gtx.Field[[Point, P2MDim], gtx.float64],
    u: gtx.Field[[EX, EY, Mode], gtx.float64],
) -> gtx.Field[[EX, EY, Point], gtx.float64]:
    return neighbor_sum(table * u(P2M), axis=P2MDim)


@on_all_backends
def test_table_lookup(backend):
    rng = np.random.default_rng(42)
    table_data = rng.normal(size=(6, 4))
    u_data = rng.normal(size=(2, 3, 4))
    table = gtx.as_field((Point, P2MDim), table_data, allocator=backend)
    u = gtx.as_field((EX, EY, Mode), u_data, allocator=backend)
    connectivity = gtx.as_connectivity(
        (Point, P2MDim),
        Mode,
        np.tile(np.arange(4, dtype=np.int32), (6, 1)),
        allocator=backend,
    )
    out = gtx.zeros({EX: (0, 2), EY: (0, 3), Point: (0, 6)}, allocator=backend)

    table_lookup.with_backend(backend)(table, u, out=out, offset_provider={P2M.value: connectivity})

    expected = np.einsum("qm,xym->xyq", table_data, u_data)
    np.testing.assert_allclose(out.asnumpy(), expected, rtol=1e-14, atol=0)
