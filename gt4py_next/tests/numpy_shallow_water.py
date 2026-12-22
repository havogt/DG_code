import numpy as np
from numpy.polynomial.legendre import legder, leggauss, legvander


def basis(xi, eta, degree):
    """Values, xi and eta derivatives of the orthonormal basis; rows are points, columns modes."""
    n = np.arange(degree + 1)
    norm = np.sqrt(n + 0.5)
    derivative = legder(np.eye(degree + 1))
    vx, vy = legvander(xi, degree) * norm, legvander(eta, degree) * norm
    dx, dy = (legvander(x, degree - 1) @ derivative * norm for x in (xi, eta))

    def products(a, b):
        return np.einsum("qm,qn->qmn", a, b).reshape(-1, (degree + 1) ** 2)

    return products(vx, vy), products(dx, vy), products(vx, dy)


def normal_flux(q, normal, gravity):
    """Flux of the shallow water equations through a face with the given normal."""
    h, hu, hv = q
    volume_flux = normal[0] * hu + normal[1] * hv
    pressure = gravity * h**2 / 2.0
    return np.stack(
        [
            volume_flux,
            volume_flux * hu / h + normal[0] * pressure,
            volume_flux * hv / h + normal[1] * pressure,
        ]
    )


def shallow_water_right_hand_side(state, gravity, wave_speed, cell_size):
    """Tendency of `state[component, x, y, mode]` with (p+1)^2 Gauss points and p+1 per face."""
    degree = round(np.sqrt(state.shape[-1])) - 1
    hx, hy = cell_size
    nodes, weights = leggauss(degree + 1)
    xi, eta = (a.ravel() for a in np.meshgrid(nodes, nodes))
    w = np.outer(weights, weights).ravel()
    phi, phi_dxi, phi_deta = basis(xi, eta, degree)

    q = np.einsum("cxym,qm->cxyq", state, phi)
    assert np.all(q[0] > 0.0)
    residual = hy / 2.0 * np.einsum("q,cxyq,qm->cxym", w, normal_flux(q, (1, 0), gravity), phi_dxi)
    residual += (
        hx / 2.0 * np.einsum("q,cxyq,qm->cxym", w, normal_flux(q, (0, 1), gravity), phi_deta)
    )

    one = np.ones_like(nodes)
    for normal, inner, outer, length in [
        ((1, 0), (one, nodes), (-one, nodes), hy),
        ((-1, 0), (-one, nodes), (one, nodes), hy),
        ((0, 1), (nodes, one), (nodes, -one), hx),
        ((0, -1), (nodes, -one), (nodes, one), hx),
    ]:
        neighbour = np.roll(state, (-normal[0], -normal[1]), axis=(1, 2))
        phi_in = basis(*inner, degree)[0]
        q_in = np.einsum("cxym,qm->cxyq", state, phi_in)
        q_out = np.einsum("cxym,qm->cxyq", neighbour, basis(*outer, degree)[0])
        flux = (normal_flux(q_in, normal, gravity) + normal_flux(q_out, normal, gravity)) / 2.0
        flux -= wave_speed / 2.0 * (q_out - q_in)
        residual -= length / 2.0 * np.einsum("q,cxyq,qm->cxym", weights, flux, phi_in)

    mass = hx * hy / 4.0 * np.einsum("q,qi,qj->ij", w, phi, phi)
    return np.linalg.solve(mass, residual[..., None])[..., 0]
