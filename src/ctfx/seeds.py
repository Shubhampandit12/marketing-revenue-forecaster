"""Deterministic seeding for the scored path."""
from __future__ import annotations
import random
import numpy as np


def set_all_seeds(seed: int) -> np.random.Generator:
    """Seed stdlib + numpy legacy global, and return a fresh Generator.

    Note: PYTHONHASHSEED must be exported by run.sh BEFORE the interpreter starts;
    setting it here is a no-op. Determinism of the Monte-Carlo engine is anchored
    to explicit np.random.SeedSequence(seed) usage, not the global state.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    return np.random.default_rng(seed)
