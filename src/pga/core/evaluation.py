"""Fitness evaluation backends (README §2.3, Model A).

The GA engine never calls ``problem.evaluate_many`` directly. It asks an
**evaluator**. Swapping the evaluator is the only difference between the
sequential GA and the master–worker GA:

* ``SerialEvaluator``   – evaluates in the master process (sequential baseline)
* ``ProcessPoolEvaluator`` – worker processes on this machine (``pga.parallel.master_worker``)
* ``HttpEvaluator``     – FastAPI workers on any machine (``pga.parallel.http_client``)

Evaluation is a pure function of the chromosome and never touches the GA's RNG,
so every backend gives exactly the same result for the same seed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from pga.problems.base import Problem


@dataclass
class EvalStats:
    """Timing collected by an evaluator, used for the φ / overhead analysis.

    * ``wall_seconds``  – time the master spent blocked inside ``evaluate()``
    * ``compute_seconds`` – total time workers spent computing f(x) (sum over chunks)
    * ``critical_compute_seconds`` – per call, the slowest chunk's compute time, summed.
      With perfect parallelism, ``wall ≈ critical compute``.
    * ``overhead_seconds`` – ``wall − critical compute``: pickling / HTTP / JSON /
      scheduling. This is the "communication" cost.
    """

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
        """Return objective values, in the same order as ``chromosomes``."""

    def close(self) -> None:
        """Release workers / connections."""


class SerialEvaluator:
    """Evaluate everything in the calling process (sequential GA)."""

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
    """Split ``range(n)`` into at most ``n_chunks`` contiguous, near-equal slices.

    Order is preserved, so concatenating chunk results gives the original order.
    """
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
