import numpy as np
import pytest

from dg_next.williamson import (
    EARTH_RADIUS,
    EARTH_ROTATION,
    GRAVITY,
    rossby_haurwitz_wave,
    steady_zonal_flow,
)

N = 64
LONGITUDE = 2 * np.pi * np.arange(N) / N
# A full circle through both poles, on which the fields are periodic; the cosine is negative on half
# of it and never zero.
LATITUDE = 2 * np.pi * (np.arange(N) + 0.5) / N
COS_LAT = np.cos(LATITUDE)[:, None]
SIN_LAT = np.sin(LATITUDE)[:, None]


def fourier_derivative(values, axis):
    """Exact derivative along `axis` of a trigonometric polynomial sampled on the N-point grid."""
    n = values.shape[axis]
    wavenumbers = 1j * n * np.fft.fftfreq(n)
    shape = [1] * values.ndim
    shape[axis] = n
    return np.fft.ifft(np.fft.fft(values, axis=axis) * wavenumbers.reshape(shape), axis=axis).real


def sample(case):
    """Sample (h, u, v) on the grid, latitude in rows and longitude in columns."""
    h, u, v = case(LONGITUDE[None, :], LATITUDE[:, None])
    assert h.shape == u.shape == v.shape == (N, N)
    return h, u, v


def relative_residual(residual, *terms):
    """Max |residual| relative to the largest term, or absolute if every term vanishes."""
    scale = max(np.max(np.abs(term)) for term in terms)
    return np.max(np.abs(residual)) / (scale if scale > 0.0 else 1.0)


def absolute_vorticity(u, v):
    """Coriolis parameter plus relative vorticity of the wind (u, v)."""
    f = 2 * EARTH_ROTATION * SIN_LAT
    zeta = (fourier_derivative(v, axis=1) - fourier_derivative(u * COS_LAT, axis=0)) / (
        EARTH_RADIUS * COS_LAT
    )
    return zeta + f


@pytest.mark.parametrize(
    "case", [steady_zonal_flow, rossby_haurwitz_wave], ids=["case 2", "case 6"]
)
def test_non_divergent(case):
    _, u, v = sample(case)
    du_dlon = fourier_derivative(u, axis=1)
    dvcos_dlat = fourier_derivative(v * COS_LAT, axis=0)
    residual = du_dlon + dvcos_dlat
    assert relative_residual(residual, du_dlon, dvcos_dlat) < 1e-10


def test_geostrophic_balance():
    h, u, v = sample(steady_zonal_flow)
    energy = GRAVITY * h + (u**2 + v**2) / 2
    coriolis = absolute_vorticity(u, v) * u
    energy_gradient = fourier_derivative(energy, axis=0) / EARTH_RADIUS
    residual = coriolis + energy_gradient
    assert relative_residual(residual, coriolis, energy_gradient) < 1e-10


def test_non_divergent_tendency():
    h, u, v = sample(rossby_haurwitz_wave)
    energy = GRAVITY * h + (u**2 + v**2) / 2
    zeta_plus_f = absolute_vorticity(u, v)
    du_dt = zeta_plus_f * v - fourier_derivative(energy, axis=1) / (EARTH_RADIUS * COS_LAT)
    dv_dt = -zeta_plus_f * u - fourier_derivative(energy, axis=0) / EARTH_RADIUS
    ddu_dt_dlon = fourier_derivative(du_dt, axis=1)
    ddv_dt_dlat = fourier_derivative(dv_dt * COS_LAT, axis=0)
    residual = ddu_dt_dlon + ddv_dt_dlat
    assert relative_residual(residual, ddu_dt_dlon, ddv_dt_dlat) < 1e-10


def test_steady_zonal_flow_point_values():
    h, u, v = steady_zonal_flow(0.3, 0.0)
    assert h[()] == pytest.approx(2998.115, abs=1e-3)
    assert u[()] == pytest.approx(38.61, rel=1e-3)
    assert v[()] == 0.0
    h_pole, _, _ = steady_zonal_flow(0.3, np.pi / 2)
    assert h_pole[()] == pytest.approx(1092.8, abs=0.1)


def test_rossby_haurwitz_point_values():
    r = 4
    omega = K = 7.848e-6
    h_south, _, _ = rossby_haurwitz_wave(0.0, -np.pi / 2)
    assert h_south[()] == pytest.approx(8000.0)
    h_north, _, _ = rossby_haurwitz_wave(0.0, np.pi / 2)
    assert h_north[()] == pytest.approx(8000.0)
    _, u, _ = rossby_haurwitz_wave(np.pi / 4, 0.0)
    assert u[()] == pytest.approx(2 * EARTH_RADIUS * omega)
    _, _, v = rossby_haurwitz_wave(-np.pi / 8, np.pi / 6)
    assert v[()] == pytest.approx(EARTH_RADIUS * K * r * np.cos(np.pi / 6) ** 3 / 2)
