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
    """optimization problem ``(S, f)`` with a chromosome encoding"""

    name: str
    encoding: Encoding
    dimension: int
    maximize: bool

    @abstractmethod
    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        """draw a feasible chromosome from S (or repair to feasibility)"""

    @abstractmethod
    def evaluate(self, x: np.ndarray) -> float:
        """objective f(x)"""

    def evaluate_many(self, xs: Sequence[np.ndarray]) -> np.ndarray:
        """batch objective values"""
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
        """recombine two parents"""

    @abstractmethod
    def mutate(
        self,
        chromosome: np.ndarray,
        rng: np.random.Generator,
        p_m: float,
    ) -> np.ndarray:
        """mutate one chromosome"""

    def repair(self, chromosome: np.ndarray) -> np.ndarray:
        """map an infeasible chromosome into F (default: identity)"""
        return chromosome
