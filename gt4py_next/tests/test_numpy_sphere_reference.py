import numpy as np
import pytest
from numpy_reference import basis
from numpy_sphere_reference import right_hand_side

from dg_next.williamson import (
    EARTH_RADIUS,
    EARTH_ROTATION,
    GRAVITY,
    rossby_haurwitz_wave,
    steady_zonal_flow,
)

WAVE_SPEED = 220.0


def interpolate(case, nx, ny, degree):
    """Modal coefficients of (h, hu, hv) per element from equidistant point values."""
    points = np.linspace(-1.0, 1.0, degree + 1)
    xi, eta = np.meshgrid(points, points, indexing="ij")
    xi = xi.ravel()
    eta = eta.ravel()
    basis_at_points = basis(xi, eta, degree).T
    dlon = 2.0 * np.pi / nx
    dtheta = np.pi / ny
    lon = (dlon * (np.arange(nx)[:, None] + (xi + 1.0) / 2.0))[:, None, :]
    lat = (-np.pi / 2.0 + dtheta * (np.arange(ny)[:, None] + (eta + 1.0) / 2.0))[None, :, :]
    h, u, v = case(lon, lat)
    state = np.stack([h, u * h, v * h])
    return np.moveaxis(np.linalg.solve(basis_at_points, np.moveaxis(state, -1, -2)), -1, -2)


def gauss_points(nx, ny, degree):
    """Longitude, latitude, L2 weight and basis at the Gauss points of each element."""
    nodes, weights_1d = np.polynomial.legendre.leggauss(degree + 1)
    xi, eta = np.meshgrid(nodes, nodes, indexing="ij")
    xi = xi.ravel()
    eta = eta.ravel()
    weights = np.multiply.outer(weights_1d, weights_1d).ravel()
    dlon = 2.0 * np.pi / nx
    dtheta = np.pi / ny
    lon = (dlon * (np.arange(nx)[:, None] + (xi + 1.0) / 2.0))[:, None, :]
    theta = -np.pi / 2.0 + dtheta * (np.arange(ny)[:, None] + (eta + 1.0) / 2.0)
    weight = dlon * dtheta / 4.0 * weights * np.cos(theta)
    lat = theta[None, :, :]
    return lon, lat, weight, basis(xi, eta, degree)


def l2_norm(error, weight):
    """L2 norm on the sphere, per variable."""
    return np.sqrt(np.einsum("kxyq,yq->k", error**2, weight))


def exact_tendency(case, lon, lat, gravity, radius, rotation):
    """Exact tendency of (h, hu, hv) in the advective form, differenced to 4th order."""
    step = 1e-3
    offsets = (-2, -1, 1, 2)

    def shifted(lon_shift, lat_shift):
        h, u, v = case(lon + lon_shift, lat + lat_shift)
        return {
            "hu": h * u,
            "hvc": h * v * np.cos(lat + lat_shift),
            "uc": u * np.cos(lat + lat_shift),
            "v": v,
            "energy": gravity * h + (u**2 + v**2) / 2,
        }

    def difference(samples):
        return (samples[0] - 8 * samples[1] + 8 * samples[2] - samples[3]) / (12 * step)

    def d_dlon(name):
        return difference([shifted(k * step, 0.0)[name] for k in offsets])

    def d_dlat(name):
        return difference([shifted(0.0, k * step)[name] for k in offsets])

    h, u, v = case(lon, lat)
    cos_lat = np.cos(lat)
    f = 2 * rotation * np.sin(lat)
    zeta = (d_dlon("v") - d_dlat("uc")) / (radius * cos_lat)
    h_t = -(d_dlon("hu") + d_dlat("hvc")) / (radius * cos_lat)
    u_t = (zeta + f) * v - d_dlon("energy") / (radius * cos_lat)
    v_t = -(zeta + f) * u - d_dlat("energy") / radius
    return np.stack([h_t, h * u_t + u * h_t, h * v_t + v * h_t])


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_steady_state(degree):
    norms = {}
    for ny in (10, 20):
        state = interpolate(steady_zonal_flow, 3, ny, degree)
        tendency = right_hand_side(state, degree, WAVE_SPEED, EARTH_RADIUS, EARTH_ROTATION, GRAVITY)
        lon, lat, weight, phi = gauss_points(3, ny, degree)
        tendency = np.einsum("kxym,mq->kxyq", tendency, phi)
        norms[ny] = l2_norm(tendency, weight)
        h, u, _ = steady_zonal_flow(lon, lat)
        f = 2 * EARTH_ROTATION * np.sin(lat)
        assert norms[ny][0] < 1e-10 * np.max(h * u) / EARTH_RADIUS
        assert norms[ny][1] < 1e-10 * np.max(np.abs(f * h * u))
    order = np.log2(norms[10][2] / norms[20][2])
    assert abs(order - degree) < 0.1


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_exact_tendency(degree):
    relative = {}
    for ny in (20, 40):
        nx = 2 * ny
        state = interpolate(rossby_haurwitz_wave, nx, ny, degree)
        tendency = right_hand_side(state, degree, WAVE_SPEED, EARTH_RADIUS, EARTH_ROTATION, GRAVITY)
        lon, lat, weight, phi = gauss_points(nx, ny, degree)
        actual = np.einsum("kxym,mq->kxyq", tendency, phi)
        expected = exact_tendency(
            rossby_haurwitz_wave, lon, lat, GRAVITY, EARTH_RADIUS, EARTH_ROTATION
        )
        relative[ny] = l2_norm(actual - expected, weight) / l2_norm(expected, weight)
    order = np.log2(relative[20] / relative[40])
    assert np.all(order >= degree - 0.2)


def random_state(nx, ny, degree):
    rng = np.random.default_rng(0)
    state = rng.normal(size=(3, nx, ny, (degree + 1) ** 2))
    state[0, :, :, 0] = 1000.0 * (1.0 + 0.1 * rng.normal(size=(nx, ny)))
    return state


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_mass(degree):
    nx, ny = 5, 4
    state = random_state(nx, ny, degree)
    tendency = right_hand_side(state, degree, WAVE_SPEED, EARTH_RADIUS, EARTH_ROTATION, GRAVITY)
    _, _, weight, phi = gauss_points(nx, ny, degree)
    h_t = np.einsum("xym,mq->xyq", tendency[0], phi)
    integrals = np.einsum("xyq,yq->xy", h_t, weight)
    assert np.abs(np.sum(integrals)) < 1e-14 * np.sum(np.abs(integrals))


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_dissipation(degree):
    """The wave speed a adds -a / (2 R) times the face integral of jump^2 cos to d/dt of u^2 / 2."""
    nx, ny = 5, 4
    state = random_state(nx, ny, degree)
    slow, fast = (
        right_hand_side(state, degree, wave_speed, EARTH_RADIUS, EARTH_ROTATION, GRAVITY)
        for wave_speed in (WAVE_SPEED, 2.0 * WAVE_SPEED)
    )
    _, _, weight, phi = gauss_points(nx, ny, degree)
    u = np.einsum("kxym,mq->kxyq", state, phi)
    added_tendency = np.einsum("kxym,mq->kxyq", fast - slow, phi)
    actual = np.einsum("kxyq,kxyq,yq->k", u, added_tendency, weight)

    nodes, weights_1d = np.polynomial.legendre.leggauss(degree + 1)
    one = np.ones(1)
    west, east, south, north = (
        np.einsum("kxym,mf->kxyf", state, basis(xi, eta, degree))
        for xi, eta in ((-one, nodes), (one, nodes), (nodes, -one), (nodes, one))
    )
    jump_lon = np.roll(west, -1, axis=1) - east
    jump_lat = south[:, :, 1:] - north[:, :, :-1]
    cos_face = np.cos(-np.pi / 2.0 + np.arange(1, ny) * np.pi / ny)
    jumps = np.pi / ny / 2.0 * np.einsum("kxyf,f->k", jump_lon**2, weights_1d)
    jumps += np.pi / nx * np.einsum("kxyf,f,y->k", jump_lat**2, weights_1d, cos_face)
    np.testing.assert_allclose(actual, -WAVE_SPEED / (2.0 * EARTH_RADIUS) * jumps, rtol=1e-11)
