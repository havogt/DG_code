import numpy as np

LEVELS = 3


def on_each_level(function, *fields):
    """Apply `function` to the arrays `fields` level by level, the last axis."""
    levels = range(fields[0].shape[-1])
    return np.stack([function(*(f[..., k] for f in fields)) for k in levels], axis=-1)


def largest_relative_error(actual, expected):
    """Largest difference on any level, relative to the largest value of `expected` there."""
    axes = tuple(range(expected.ndim - 1))
    return np.max(np.max(np.abs(actual - expected), axes) / np.max(np.abs(expected), axes))
