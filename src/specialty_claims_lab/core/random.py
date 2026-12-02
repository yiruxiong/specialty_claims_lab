"""Reproducibility helpers. Every stochastic routine takes an explicit seed or Generator."""

from __future__ import annotations

import numpy as np

SeedLike = int | np.random.Generator | None


def make_rng(seed: SeedLike = None) -> np.random.Generator:
    """Return a NumPy Generator from an int seed, an existing Generator, or None."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def spawn(rng: np.random.Generator, n: int) -> list[np.random.Generator]:
    """Independent child generators, so sub-simulations stay reproducible when reordered."""
    return [np.random.default_rng(s) for s in rng.bit_generator.seed_seq.spawn(n)]  # type: ignore[attr-defined]
