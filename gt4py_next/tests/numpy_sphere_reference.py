import numpy as np
from numpy_reference import basis


def _fluxes(state, gravity):
    """Fluxes (F, G) in longitude and latitude, without the factors cos(theta) and 1 / radius."""
    h, hu, hv = state
    pressure = gravity * h**2 / 2.0
    u = hu / h
    v = hv / h
    flux_lon = np.stack([hu, hu * u + pressure, hu * v])
    flux_lat = np.stack([hv, hu * v, hv * v + pressure])
    return flux_lon, flux_lat


def right_hand_side(u, degree, wave_speed, radius, rotation, gravity):
    """
    Integrate the spherical shallow water DG weak form and solve its mass systems.

    `u[k, x, y, m]` is the coefficient of mode m of h, hu, hv (k = 0, 1, 2) in the element x in
    longitude and y in latitude, counted from the south pole. All integrals, also the one in the
    mass matrix, use degree + 1 Gauss-Legendre points per direction.
    """
    _, nx, ny, n_mode = u.shape
    assert n_mode == (degree + 1) ** 2
    dlon = 2.0 * np.pi / nx
    dtheta = np.pi / ny

    nodes_1d, weights_1d = np.polynomial.legendre.leggauss(degree + 1)
    xi, eta = np.meshgrid(nodes_1d, nodes_1d, indexing="ij")
    xi = xi.ravel()
    eta = eta.ravel()
    weights = np.multiply.outer(weights_1d, weights_1d).ravel()
    phi = basis(xi, eta, degree)
    phi_dxi = basis(xi, eta, degree, "xi")
    phi_deta = basis(xi, eta, degree, "eta")

    theta = -np.pi / 2.0 + (np.arange(ny)[:, None] + (eta + 1.0) / 2.0) * dtheta
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    state = np.einsum("kxym,mq->kxyq", u, phi)
    h, hu, hv = state
    wind_u = hu / h
    f = 2.0 * rotation * sin_theta
    coriolis_metric = f * cos_theta + wind_u * sin_theta / radius
    source = np.stack(
        [
            np.zeros_like(h),
            coriolis_metric * hv,
            -gravity * h**2 * sin_theta / (2.0 * radius) - coriolis_metric * hu,
        ]
    )
    flux_lon, flux_lat = _fluxes(state, gravity)

    volume = (
        dtheta / (2.0 * radius) * np.einsum("q,kxyq,mq->kxym", weights, flux_lon, phi_dxi)
        + dlon
        / (2.0 * radius)
        * np.einsum("q,kxyq,mq->kxym", weights, flux_lat * cos_theta, phi_deta)
        + dlon * dtheta / 4.0 * np.einsum("q,kxyq,mq->kxym", weights, source, phi)
    )

    face_latitude = -np.pi / 2.0 + np.arange(ny + 1) * dtheta
    cos_faces = np.cos(face_latitude)
    # cos(pi / 2) is not exactly zero in floating point
    cos_faces[0] = 0.0
    cos_faces[-1] = 0.0
    one = np.ones(1)
    face_data = [
        ((1, 0), 1, -1, one, nodes_1d, -one, nodes_1d, dtheta / 2.0, 1.0),
        ((-1, 0), 1, 1, -one, nodes_1d, one, nodes_1d, dtheta / 2.0, 1.0),
        ((0, 1), 2, -1, nodes_1d, one, nodes_1d, -one, dlon / 2.0, cos_faces[1:, None]),
        ((0, -1), 2, 1, nodes_1d, -one, nodes_1d, one, dlon / 2.0, cos_faces[:-1, None]),
    ]
    boundary = np.zeros_like(u)
    for normal, axis, shift, xi_in, eta_in, xi_out, eta_out, face_length, cos_face in face_data:
        phi_in = basis(xi_in, eta_in, degree)
        phi_out = basis(xi_out, eta_out, degree)
        state_in = np.einsum("kxym,mf->kxyf", u, phi_in)
        state_out = np.einsum("kxym,mf->kxyf", np.roll(u, shift=shift, axis=axis), phi_out)
        flux_in_lon, flux_in_lat = _fluxes(state_in, gravity)
        flux_out_lon, flux_out_lat = _fluxes(state_out, gravity)
        flux = (
            normal[0] * (flux_in_lon + flux_out_lon) + normal[1] * (flux_in_lat + flux_out_lat)
        ) / 2.0 - wave_speed * (state_out - state_in) / 2.0
        boundary += (
            face_length / radius * cos_face * np.einsum("f,kxyf,mf->kxym", weights_1d, flux, phi_in)
        )

    mass = dlon * dtheta / 4.0 * np.einsum("yq,iq,jq->yij", cos_theta * weights, phi, phi)
    residual = volume - boundary
    per_row = residual.transpose(2, 3, 0, 1).reshape(ny, n_mode, -1)
    tendency = np.linalg.solve(mass, per_row)
    return tendency.reshape(ny, n_mode, 3, nx).transpose(2, 3, 0, 1)
