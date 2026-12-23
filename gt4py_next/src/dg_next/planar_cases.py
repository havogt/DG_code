import numpy as np


def sine(x, y):
    """sin(2 pi x) sin(2 pi y)"""
    return np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)


def cosine_bell(x, y):
    """
    (1 + cos(pi r / R)) / 2 for r < R = 0.1 and 0 elsewhere, where r is the distance to the
    middle of the unit square. Its second derivative jumps at r = R.
    """
    radius = 0.1
    r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
    return np.where(r < radius, 0.5 * (1.0 + np.cos(np.pi * r / radius)), 0.0)


def vortex(x, y, t, gravity):
    """
    Vortex in cyclostrophic balance, g dh/dr = v_theta^2 / r with
    v_theta = V (r/s) exp((1 - r^2/s^2)/2), V = 0.25 and s = 1/16, carried by a constant flow
    on the periodic unit square.
    """
    mean_u, mean_v = 0.5, 0.25
    radius = 1.0 / 16.0
    swirl_speed = 0.25
    depth = 1.0
    x = (x - mean_u * t) % 1.0 - 0.5
    y = (y - mean_v * t) % 1.0 - 0.5
    r2 = (x**2 + y**2) / radius**2
    swirl = swirl_speed / radius * np.exp((1.0 - r2) / 2.0)
    u = mean_u - swirl * y
    v = mean_v + swirl * x
    h = depth - swirl_speed**2 / (2.0 * gravity) * np.exp(1.0 - r2)
    return h, h * u, h * v


def height_bump(x, y):
    """Gaussian bump of 100 m on a depth of 1000 m, at rest in the middle of a square of 1e7 m."""
    h = 1000.0 + 100.0 * np.exp(-((x - 5e6) ** 2 + (y - 5e6) ** 2) / (2.0 * 5e5**2))
    return h, np.zeros_like(h), np.zeros_like(h)
