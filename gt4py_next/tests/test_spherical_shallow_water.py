import gt4py.next as gtx
import numpy as np
import pytest
from backends import on_all_backends
from levels import LEVELS, largest_relative_error, on_each_level
from numpy_reference import basis
from numpy_sphere_reference import right_hand_side as numpy_right_hand_side

from dg_next.dimensions import EX, EY, K, Mode
from dg_next.halo import with_periodic_halo
from dg_next.reference_element import element_connectivities, reference_element
from dg_next.spherical_geometry import spherical_geometry
from dg_next.spherical_shallow_water import right_hand_side
from dg_next.williamson import EARTH_RADIUS, EARTH_ROTATION, GRAVITY

NX = 5
NY = 4
CELL_SIZE = (EARTH_RADIUS * 2.0 * np.pi / NX, EARTH_RADIUS * np.pi / NY)
WAVE_SPEED = 400.0
MEAN_DEPTH = 5000.0
MAX_VELOCITY = 40.0
MODE0 = 2.0 * np.array([MEAN_DEPTH, MEAN_DEPTH * MAX_VELOCITY, MEAN_DEPTH * MAX_VELOCITY])


def evaluate_rhs(state, backend, with_halo=with_periodic_halo):
    n_mode = state.shape[-2]
    degree = round(np.sqrt(n_mode)) - 1
    domain = {EX: (0, NX), EY: (0, NY), Mode: (0, n_mode), K: (0, LEVELS)}
    out = tuple(gtx.zeros(domain, allocator=backend) for _ in state)
    right_hand_side.with_backend(backend)(
        tuple(
            with_halo(gtx.as_field(domain, component, allocator=backend), allocator=backend)
            for component in state
        ),
        reference_element(degree, allocator=backend),
        spherical_geometry(degree, NY, allocator=backend),
        EARTH_RADIUS,
        EARTH_ROTATION,
        GRAVITY,
        WAVE_SPEED,
        CELL_SIZE,
        out=out,
        offset_provider=element_connectivities(degree, allocator=backend),
    )
    return np.stack([component.asnumpy() for component in out])


def random_state(degree):
    """
    Mode 0 of h is 2 * MEAN_DEPTH, mode 0 of hu and hv up to 2 * MEAN_DEPTH * MAX_VELOCITY
    in magnitude, all other modes a few percent of that, so that h > 0 at all points.
    """
    n_mode = (degree + 1) ** 2
    rng = np.random.default_rng(321 + degree)
    mode_0 = rng.uniform(-1.0, 1.0, size=(3, NX, NY, LEVELS))
    mode_0[0] = 1.0
    state = np.zeros((3, NX, NY, n_mode, LEVELS))
    state[..., 0, :] = MODE0[:, None, None, None] * mode_0
    noise = rng.normal(size=(3, NX, NY, n_mode - 1, LEVELS))
    state[..., 1:, :] = 0.02 * MODE0[:, None, None, None, None] * noise
    return state


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_random_state(degree, backend):
    state = random_state(degree)
    actual = evaluate_rhs(state, backend)
    expected = on_each_level(
        lambda u: numpy_right_hand_side(
            u, degree, WAVE_SPEED, EARTH_RADIUS, EARTH_ROTATION, GRAVITY
        ),
        state,
    )
    for component in range(3):
        assert largest_relative_error(actual[component], expected[component]) < 1e-12


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_mass_conservation(degree, backend):
    state = random_state(degree)
    tendency = evaluate_rhs(state, backend)
    nodes, weights_1d = np.polynomial.legendre.leggauss(degree + 1)
    xi, eta = np.meshgrid(nodes, nodes, indexing="ij")
    h_t = np.einsum("xymk,mq->xyqk", tendency[0], basis(xi.ravel(), eta.ravel(), degree))
    quad_weight = np.multiply.outer(weights_1d, weights_1d).ravel()
    theta = -np.pi / 2.0 + (np.arange(NY)[:, None] + (eta.ravel() + 1.0) / 2.0) * (np.pi / NY)
    integrals = np.einsum("xyqk,yq->xyk", h_t, quad_weight * np.cos(theta))
    total = np.abs(np.sum(integrals, axis=(0, 1)))
    assert np.all(total < 1e-13 * np.sum(np.abs(integrals), axis=(0, 1)))


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_no_flux_through_poles(degree, backend):
    def with_other_values_beyond_poles(u, allocator):
        padded = with_periodic_halo(u, allocator=allocator)
        for row in (-1, NY):
            padded[EY(row)] = 1.5 * padded[EY(row)]
        return padded

    state = random_state(degree)
    np.testing.assert_array_equal(
        evaluate_rhs(state, backend, with_other_values_beyond_poles),
        evaluate_rhs(state, backend),
    )
