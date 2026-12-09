from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from pga.problems.base import Problem


@dataclass
class EvalStats:

    calls: int = 0
    individuals: int = 0
    wall_seconds: float = 0.0
    compute_seconds: float = 0.0
    critical_compute_seconds: float = 0.0

    def add(self, n: int, wall: float, chunk_compute: Sequence[float]) -> None:
        self.calls += 1
        self.individuals += int(n)
        self.wall_seconds += float(wall)
        self.compute_seconds += float(sum(chunk_compute))
        self.critical_compute_seconds += float(max(chunk_compute, default=0.0))

    @property
    def overhead_seconds(self) -> float:
        return max(0.0, self.wall_seconds - self.critical_compute_seconds)

    def as_dict(self) -> dict:
        return {
            "eval_calls": self.calls,
            "eval_individuals": self.individuals,
            "eval_wall_seconds": self.wall_seconds,
            "eval_compute_seconds": self.compute_seconds,
            "eval_critical_compute_seconds": self.critical_compute_seconds,
            "eval_overhead_seconds": self.overhead_seconds,
        }


class Evaluator(Protocol):
    stats: EvalStats

    def evaluate(self, chromosomes: Sequence[np.ndarray]) -> np.ndarray:
        """Return objective values, in the same order as chromosomes"""

    def close(self) -> None:
        """Release workers / connections"""


class SerialEvaluator:
    """evaluate everything in the calling process (sequential GA)"""

    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        self.stats = EvalStats()

    def evaluate(self, chromosomes: Sequence[np.ndarray]) -> np.ndarray:
        t0 = time.perf_counter()
        objectives = self.problem.evaluate_many(chromosomes)
        dt = time.perf_counter() - t0
        self.stats.add(len(chromosomes), dt, [dt])
        return objectives

    def close(self) -> None:
        pass

    def __enter__(self) -> SerialEvaluator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def split_chunks(n: int, n_chunks: int) -> list[slice]:
    if n <= 0:
        return []
    n_chunks = max(1, min(int(n_chunks), n))
    base, extra = divmod(n, n_chunks)
    slices: list[slice] = []
    start = 0
    for i in range(n_chunks):
        size = base + (1 if i < extra else 0)
        slices.append(slice(start, start + size))
        start += size
    return slices
