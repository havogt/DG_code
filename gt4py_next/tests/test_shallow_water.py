import gt4py.next as gtx
import numpy as np
import pytest
from backends import on_all_backends
from levels import LEVELS, largest_relative_error, on_each_level
from numpy_shallow_water import shallow_water_right_hand_side

from dg_next.dimensions import EX, EY, K, Mode
from dg_next.halo import with_periodic_halo
from dg_next.reference_element import element_connectivities, reference_element
from dg_next.shallow_water import right_hand_side

NX = 5
NY = 4
CELL_SIZE = (0.7, 1.1)
GRAVITY = 9.81
WAVE_SPEED = 13.0


def evaluate_rhs(state, backend):
    n_mode = state.shape[-2]
    degree = round(np.sqrt(n_mode)) - 1
    domain = {EX: (0, NX), EY: (0, NY), Mode: (0, n_mode), K: (0, LEVELS)}
    out = tuple(gtx.zeros(domain, allocator=backend) for _ in state)
    right_hand_side.with_backend(backend)(
        tuple(
            with_periodic_halo(
                gtx.as_field(domain, component, allocator=backend), allocator=backend
            )
            for component in state
        ),
        reference_element(degree, allocator=backend),
        GRAVITY,
        WAVE_SPEED,
        CELL_SIZE,
        out=out,
        offset_provider=element_connectivities(degree, allocator=backend),
    )
    return np.stack([component.asnumpy() for component in out])


def constant_state(degree, values):
    state = np.zeros((3, NX, NY, (degree + 1) ** 2, LEVELS))
    state[..., 0, :] = 2.0 * np.asarray(values)[:, None, None, None]
    return state


def random_state(degree):
    noise = np.random.default_rng(321 + degree).normal(size=(3, NX, NY, (degree + 1) ** 2, LEVELS))
    amplitude = np.array([0.1, 1.0, 1.0])[:, None, None, None, None]
    return constant_state(degree, (5.0, 3.0, -2.0)) + amplitude * noise


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_random_state(degree, backend):
    state = random_state(degree)
    actual = evaluate_rhs(state, backend)
    expected = on_each_level(
        lambda u: shallow_water_right_hand_side(u, GRAVITY, WAVE_SPEED, CELL_SIZE), state
    )
    for component in range(3):
        assert largest_relative_error(actual[component], expected[component]) < 1e-13


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_constant_state(degree, backend):
    h, hu, hv = 5.0, 15.0, -10.0
    tendency = evaluate_rhs(constant_state(degree, (h, hu, hv)), backend)
    largest_flux = hu**2 / h + GRAVITY * h**2 / 2.0
    assert np.max(np.abs(tendency)) < 1e-13 * largest_flux / min(CELL_SIZE) * (degree + 1) ** 2


@pytest.mark.parametrize("degree", [1, 2, 3])
@on_all_backends
def test_conservation(degree, backend):
    mean_tendency = evaluate_rhs(random_state(degree), backend)[..., 0, :]
    total = np.abs(np.sum(mean_tendency, axis=(1, 2)))
    assert np.all(total < 1e-13 * np.sum(np.abs(mean_tendency), axis=(1, 2)))
