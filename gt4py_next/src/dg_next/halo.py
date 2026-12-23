import gt4py.next as gtx

from dg_next.dimensions import EX, EY


def with_periodic_halo(u: gtx.Field, allocator=None) -> gtx.Field:
    """Add one periodic halo element on each side of `u`, whose elements are numbered from 0."""
    nx = u.domain[EX].value.stop
    ny = u.domain[EY].value.stop
    domain = dict(zip(u.domain.dims, u.domain.ranges, strict=True))
    domain |= {EX: (-1, nx + 1), EY: (-1, ny + 1)}
    padded = gtx.zeros(domain, allocator=allocator)
    padded[u.domain] = u
    padded[EX(-1)] = padded[EX(nx - 1)]
    padded[EX(nx)] = padded[EX(0)]
    padded[EY(-1)] = padded[EY(ny - 1)]
    padded[EY(ny)] = padded[EY(0)]
    return padded
