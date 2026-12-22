import numpy as np


def vortex(x, y, t, gravity):
    """
    Vortex in cyclostrophic balance, g dh/dr = v_theta^2 / r with
    v_theta = V (r/s) exp((1 - r^2/s^2)/2), carried by a constant flow on the periodic
    unit square.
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
    """Gaussian depth perturbation at rest on the square of side 1e7."""
    h = 1000.0 + 100.0 * np.exp(-((x - 5e6) ** 2 + (y - 5e6) ** 2) / (2.0 * 5e5**2))
    return h, np.zeros_like(h), np.zeros_like(h)
