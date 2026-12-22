import numpy as np
import pytest
from numpy.polynomial import legendre
from numpy_reference import basis

from dg_next.dimensions import EY
from dg_next.spherical_geometry import spherical_geometry

ROWS = 6


def quadrature_latitudes(degree, rows):
    """Latitude of every quadrature point of every row, by explicit loops over row and point."""
    n = degree + 1
    nodes, _ = legendre.leggauss(n)
    band = np.pi / rows
    theta = np.empty((rows, n**2))
    for row in range(rows):
        for m in range(n):
            for i in range(n):
                theta[row, m * n + i] = -np.pi / 2 + (row + (nodes[i] + 1.0) / 2.0) * band
    return theta


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_trigonometric_tables(degree):
    theta = quadrature_latitudes(degree, ROWS)
    geometry = spherical_geometry(degree, ROWS)
    np.testing.assert_allclose(geometry.cos_quad.asnumpy(), np.cos(theta), rtol=0, atol=1e-15)
    np.testing.assert_allclose(geometry.sin_quad.asnumpy(), np.sin(theta), rtol=0, atol=1e-15)


def test_domains():
    geometry = spherical_geometry(1, ROWS)
    for field, start in [
        (geometry.cos_quad, 0),
        (geometry.sin_quad, 0),
        (geometry.cos_north, -1),
        (geometry.inverse_mass, 0),
    ]:
        rows = field.domain[EY].value
        assert (rows.start, rows.stop) == (start, ROWS)


def test_cos_north():
    cos_north = spherical_geometry(1, ROWS).cos_north.asnumpy()
    band = np.pi / ROWS
    for row in range(-1, ROWS):
        if row in (-1, ROWS - 1):
            assert cos_north[row + 1] == 0.0
        else:
            assert cos_north[row + 1] == pytest.approx(
                np.cos(-np.pi / 2 + (row + 1) * band), abs=1e-15
            )


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_inverse_mass(degree):
    geometry = spherical_geometry(degree, ROWS)
    n = degree + 1
    nodes, weights = legendre.leggauss(n)
    xi, eta = np.meshgrid(nodes, nodes, indexing="ij")
    quad_weight = np.multiply.outer(weights, weights).ravel()
    phi = basis(xi.ravel(), eta.ravel(), degree)
    theta = quadrature_latitudes(degree, ROWS)
    for row in range(ROWS):
        mass = np.einsum("iq,q,jq->ij", phi, quad_weight * np.cos(theta[row]), phi)
        product = geometry.inverse_mass.asnumpy()[row] @ mass
        np.testing.assert_allclose(product, np.eye(n**2), rtol=0, atol=1e-12)


def sphere_area(degree, rows):
    """Area of the sphere from the row quadrature, whose exact value is 4 pi."""
    geometry = spherical_geometry(degree, rows)
    _, weights = legendre.leggauss(degree + 1)
    quad_weight = np.multiply.outer(weights, weights).ravel()
    return 2 * np.pi * (np.pi / rows) / 4 * np.sum(quad_weight * geometry.cos_quad.asnumpy())


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_area_convergence(degree):
    error = {rows: abs(sphere_area(degree, rows) - 4 * np.pi) for rows in (4, 8)}
    order = np.log2(error[4] / error[8])
    assert order >= 2 * degree + 2
