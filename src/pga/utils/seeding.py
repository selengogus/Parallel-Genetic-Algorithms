"""Reproducible RNG helpers. Every GA run and island must take an explicit seed."""

from __future__ import annotations

import numpy as np


def make_rng(seed: int | None = None) -> np.random.Generator:
    """Return a NumPy Generator. ``seed=None`` is non-reproducible (OS entropy)."""
    return np.random.default_rng(seed)


def spawn_seed(rng: np.random.Generator) -> int:
    """Derive an independent integer seed from an existing generator."""
    return int(rng.integers(0, 2**31 - 1))
