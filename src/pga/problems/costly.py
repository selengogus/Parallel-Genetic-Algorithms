from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from pga.problems.base import Problem


def burn_cpu(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


class CostlyProblem(Problem):
    def __init__(self, inner: Problem, cost_ms: float) -> None:
        if cost_ms < 0:
            raise ValueError("cost_ms must be >= 0")
        self.inner = inner
        self.cost_seconds = float(cost_ms) / 1000.0
        self.name = f"{inner.name}+{cost_ms:g}ms"
        self.encoding = inner.encoding
        self.dimension = inner.dimension
        self.maximize = inner.maximize
        self.known_optimum = getattr(inner, "known_optimum", None)

    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        return self.inner.random_solution(rng)

    def evaluate(self, x: np.ndarray) -> float:
        burn_cpu(self.cost_seconds)
        return self.inner.evaluate(x)

    def evaluate_many(self, xs: Sequence[np.ndarray]) -> np.ndarray:
        burn_cpu(self.cost_seconds * len(xs))
        return self.inner.evaluate_many(xs)

    def crossover(self, parent_a, parent_b, rng, p_c):
        return self.inner.crossover(parent_a, parent_b, rng, p_c)

    def mutate(self, chromosome, rng, p_m):
        return self.inner.mutate(chromosome, rng, p_m)

    def repair(self, chromosome: np.ndarray) -> np.ndarray:
        return self.inner.repair(chromosome)
