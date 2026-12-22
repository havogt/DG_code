import numpy as np

P = [
    lambda x: np.ones_like(x),
    lambda x: x,
    lambda x: (3.0 * x**2 - 1.0) / 2.0,
    lambda x: (5.0 * x**3 - 3.0 * x) / 2.0,
]
D = [
    lambda x: np.zeros_like(x),
    lambda x: np.ones_like(x),
    lambda x: 3.0 * x,
    lambda x: (15.0 * x**2 - 3.0) / 2.0,
]


def basis(xi, eta, degree, derivative=None):
    values = []
    for m in range(degree + 1):
        for n in range(degree + 1):
            normalization = np.sqrt((2 * m + 1) * (2 * n + 1)) / 2.0
            px = P[m](xi) if derivative != "xi" else D[m](xi)
            py = P[n](eta) if derivative != "eta" else D[n](eta)
            values.append(normalization * px * py)
    return np.stack(values)


def right_hand_side(u, degree, velocity, wave_speed, cell_size):
    """Integrate the periodic DG weak form and solve its element mass systems."""
    nx, ny, n_mode = u.shape
    assert n_mode == (degree + 1) ** 2
    hx, hy = cell_size
    nodes_1d, weights_1d = np.polynomial.legendre.leggauss(degree + 3)
    xi, eta = np.meshgrid(nodes_1d, nodes_1d, indexing="ij")
    xi = xi.ravel()
    eta = eta.ravel()
    weights = np.multiply.outer(weights_1d, weights_1d).ravel()
    phi = basis(xi, eta, degree)
    phi_dxi = basis(xi, eta, degree, "xi")
    phi_deta = basis(xi, eta, degree, "eta")

    u_quad = np.einsum("xym,mq->xyq", u, phi)
    volume = hy / 2.0 * velocity[0] * np.einsum(
        "q,xyq,mq->xym", weights, u_quad, phi_dxi
    ) + hx / 2.0 * velocity[1] * np.einsum("q,xyq,mq->xym", weights, u_quad, phi_deta)

    one = np.ones(1)
    face_data = [
        ((1, 0), 0, -1, one, nodes_1d, -one, nodes_1d, hy / 2.0),
        ((-1, 0), 0, 1, -one, nodes_1d, one, nodes_1d, hy / 2.0),
        ((0, 1), 1, -1, nodes_1d, one, nodes_1d, -one, hx / 2.0),
        ((0, -1), 1, 1, nodes_1d, -one, nodes_1d, one, hx / 2.0),
    ]
    boundary = np.zeros_like(u)
    for normal, axis, shift, xi_in, eta_in, xi_out, eta_out, face_length in face_data:
        normal_velocity = velocity[0] * normal[0] + velocity[1] * normal[1]
        phi_in = basis(xi_in, eta_in, degree)
        phi_out = basis(xi_out, eta_out, degree)
        u_in = np.einsum("xym,mf->xyf", u, phi_in)
        u_out = np.einsum("xym,mf->xyf", np.roll(u, shift=shift, axis=axis), phi_out)
        flux = normal_velocity * (u_in + u_out) / 2.0 - wave_speed * (u_out - u_in) / 2.0
        boundary += face_length * np.einsum("f,xyf,mf->xym", weights_1d, flux, phi_in)

    mass = hx * hy / 4.0 * np.einsum("q,iq,jq->ij", weights, phi, phi)
    residual = (volume - boundary).reshape(nx * ny, n_mode).T
    return np.linalg.solve(mass, residual).T.reshape(nx, ny, n_mode)
