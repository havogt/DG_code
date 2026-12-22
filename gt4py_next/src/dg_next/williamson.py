import numpy as np

EARTH_RADIUS = 6.37122e6
EARTH_ROTATION = 7.292e-5
GRAVITY = 9.80616


def steady_zonal_flow(longitude, latitude):
    """
    Test case 2 of Williamson et al. (1992), a steady zonal flow around the globe in 12 days;
    returns (h, u, v).

    The flow axis is not rotated: u is purely zonal, v vanishes.
    """
    _, lat = np.broadcast_arrays(longitude, latitude)
    u0 = 2 * np.pi * EARTH_RADIUS / (12 * 86400)
    h = (2.94e4 - (EARTH_RADIUS * EARTH_ROTATION * u0 + u0**2 / 2) * np.sin(lat) ** 2) / GRAVITY
    u = u0 * np.cos(lat)
    return h, u, np.zeros_like(h)


def rossby_haurwitz_wave(longitude, latitude):
    """
    Test case 6 of Williamson et al. (1992), a Rossby-Haurwitz wave of number 4;
    returns (h, u, v).
    """
    r = 4
    omega = K = 7.848e-6
    h0 = 8000
    lon, lat = np.broadcast_arrays(longitude, latitude)
    cos_lat = np.cos(lat)
    sin_lat = np.sin(lat)

    a = (
        omega / 2 * (2 * EARTH_ROTATION + omega) * cos_lat**2
        + K**2 / 4 * cos_lat ** (2 * r) * ((r + 1) * cos_lat**2 + 2 * r**2 - r - 2)
        - K**2 * r**2 / 2 * cos_lat ** (2 * r - 2)
    )
    b = (
        2
        * (EARTH_ROTATION + omega)
        * K
        / ((r + 1) * (r + 2))
        * cos_lat**r
        * (r**2 + 2 * r + 2 - (r + 1) ** 2 * cos_lat**2)
    )
    c = K**2 / 4 * cos_lat ** (2 * r) * ((r + 1) * cos_lat**2 - (r + 2))

    h = h0 + EARTH_RADIUS**2 / GRAVITY * (a + b * np.cos(r * lon) + c * np.cos(2 * r * lon))
    u = EARTH_RADIUS * (
        omega * cos_lat + K * cos_lat ** (r - 1) * (r * sin_lat**2 - cos_lat**2) * np.cos(r * lon)
    )
    v = -EARTH_RADIUS * K * r * cos_lat ** (r - 1) * sin_lat * np.sin(r * lon)
    return h, u, v
