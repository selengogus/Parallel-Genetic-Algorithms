"""Problem interface from README §5: every GA engine talks only to this ABC.

Engines call ``random_solution``, ``evaluate`` / ``evaluate_many``, ``crossover``,
``mutate``, and ``repair``. Encoding-specific operators live in ``pga.core.operators``
and are wired by each concrete problem.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Sequence

import numpy as np


class Encoding(str, Enum):
    REAL = "real"
    PERMUTATION = "permutation"
    BINARY = "binary"


class Problem(ABC):
    """Optimization problem ``(S, f)`` with a chromosome encoding.

    ``evaluate`` returns the raw objective ``f(x)``. Fitness used by selection is
    ``+f`` when ``maximize`` is true and ``-f`` when we minimise, so tournament
    and elitism always maximise fitness.
    """

    name: str
    encoding: Encoding
    dimension: int
    maximize: bool

    @abstractmethod
    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        """Draw a feasible chromosome from ``S`` (or repair to feasibility)."""

    @abstractmethod
    def evaluate(self, x: np.ndarray) -> float:
        """Objective ``f(x)``. Do not invert for minimisation here."""

    def evaluate_many(self, xs: Sequence[np.ndarray]) -> np.ndarray:
        """Batch objective values. Override when a vectorised form exists."""
        return np.fromiter((self.evaluate(x) for x in xs), dtype=float, count=len(xs))

    def to_fitness(self, objective: float) -> float:
        return float(objective) if self.maximize else -float(objective)

    def fitness_many(self, objectives: np.ndarray) -> np.ndarray:
        obj = np.asarray(objectives, dtype=float)
        return obj if self.maximize else -obj

    @abstractmethod
    def crossover(
        self,
        parent_a: np.ndarray,
        parent_b: np.ndarray,
        rng: np.random.Generator,
        p_c: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recombine two parents. If ``rng.random() >= p_c``, return copies."""

    @abstractmethod
    def mutate(
        self,
        chromosome: np.ndarray,
        rng: np.random.Generator,
        p_m: float,
    ) -> np.ndarray:
        """Mutate one chromosome. ``p_m`` meaning is encoding-specific (see operators)."""

    def repair(self, chromosome: np.ndarray) -> np.ndarray:
        """Map an infeasible chromosome into ``F``. Default: identity."""
        return chromosome
