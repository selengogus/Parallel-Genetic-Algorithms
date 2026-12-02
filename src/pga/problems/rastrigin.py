"""Rastrigin function (continuous, real encoding). README §3 Problem 1.

    minimise  f(x) = 10n + Σ_i [ x_i² − 10 cos(2π x_i) ]
    x_i ∈ [−5.12, 5.12],   optimum f(0,…,0) = 0
"""

from __future__ import annotations

import numpy as np

from pga.core.operators import gaussian_mutate, sbx
from pga.problems.base import Encoding, Problem

RASTRIGIN_BOUND = 5.12


class RastriginProblem(Problem):
    def __init__(
        self,
        n: int = 10,
        *,
        sbx_eta: float = 15.0,
        gaussian_sigma_frac: float = 0.1,
    ) -> None:
        if n < 1:
            raise ValueError("n must be >= 1")
        self.name = f"rastrigin_n{n}"
        self.encoding = Encoding.REAL
        self.dimension = int(n)
        self.maximize = False
        self.low = -RASTRIGIN_BOUND
        self.high = RASTRIGIN_BOUND
        self.sbx_eta = float(sbx_eta)
        self.gaussian_sigma_frac = float(gaussian_sigma_frac)
        self.known_optimum = 0.0

    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.low, self.high, size=self.dimension)

    def evaluate(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        return float(10.0 * self.dimension + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))

    def evaluate_many(self, xs) -> np.ndarray:
        X = np.stack([np.asarray(x, dtype=float) for x in xs], axis=0)
        return 10.0 * self.dimension + np.sum(X * X - 10.0 * np.cos(2.0 * np.pi * X), axis=1)

    def crossover(
        self,
        parent_a: np.ndarray,
        parent_b: np.ndarray,
        rng: np.random.Generator,
        p_c: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        return sbx(
            parent_a,
            parent_b,
            rng,
            p_c=p_c,
            eta=self.sbx_eta,
            low=self.low,
            high=self.high,
        )

    def mutate(
        self,
        chromosome: np.ndarray,
        rng: np.random.Generator,
        p_m: float,
    ) -> np.ndarray:
        sigma = self.gaussian_sigma_frac * (self.high - self.low)
        return gaussian_mutate(
            chromosome,
            rng,
            p_m=p_m,
            sigma=sigma,
            low=self.low,
            high=self.high,
        )
