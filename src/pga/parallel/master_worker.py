"""Model A — master–worker (global parallel GA), README §2.3 / Phase 2.

One population. Selection, crossover, mutation and replacement stay on the
master. Each generation the offspring are split into chunks and the chunks are
evaluated on ``p`` worker processes at the same time.

    master:  breed ──► split into p chunks ──► wait ──► merge ──► replace
    workers:                 └─► f(chunk_1) … f(chunk_p) ─┘

Two backends share the same engine (``pga.core.ga.evolve``):

* ``ProcessPoolEvaluator`` (this file) – processes on one machine.
* ``HttpEvaluator`` (``pga.parallel.http_client``) – FastAPI workers on any machine.

Workers only compute f(x); they never touch the GA's random generator, so
for the same seed the result is **identical** to the sequential GA.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

import numpy as np

from pga.core.evaluation import EvalStats, Evaluator, split_chunks
from pga.core.ga import GAConfig, GAResult, evolve
from pga.problems.base import Problem

# ---------------------------------------------------------------------------
# Worker side (runs inside each child process)
# ---------------------------------------------------------------------------

_WORKER_PROBLEM: Problem | None = None


def _init_worker(problem: Problem) -> None:
    """Runs once per worker process: keep the problem so it is not re-sent every call."""
    global _WORKER_PROBLEM
    _WORKER_PROBLEM = problem


def _evaluate_chunk(chunk: np.ndarray) -> tuple[np.ndarray, float]:
    """Evaluate one chunk (2-D array, one chromosome per row). Returns (objectives, compute seconds)."""
    assert _WORKER_PROBLEM is not None, "worker not initialised"
    t0 = time.perf_counter()
    objectives = _WORKER_PROBLEM.evaluate_many(list(chunk))
    return np.asarray(objectives, dtype=float), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Master side
# ---------------------------------------------------------------------------


class ProcessPoolEvaluator:
    """Evaluate chromosomes on ``n_workers`` local processes.

    ``chunks_per_worker`` > 1 gives smaller chunks (better load balance when
    evaluation times vary, at the cost of more messages).
    The pool lives as long as the evaluator, so processes start only once.
    """

    def __init__(
        self,
        problem: Problem,
        n_workers: int,
        *,
        chunks_per_worker: int = 1,
        start_method: str | None = None,
    ) -> None:
        if n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        self.problem = problem
        self.n_workers = int(n_workers)
        self.chunks_per_worker = max(1, int(chunks_per_worker))
        ctx = mp.get_context(start_method) if start_method else None
        self._pool = ProcessPoolExecutor(
            max_workers=self.n_workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(problem,),
        )
        self.stats = EvalStats()
        self._warm_up()

    def _warm_up(self) -> None:
        """Start every process now, so start-up time is not counted as GA time."""
        dummy = np.stack([self.problem.random_solution(np.random.default_rng(0))])
        futures = [self._pool.submit(_noop, dummy) for _ in range(self.n_workers * 2)]
        for f in futures:
            f.result()

    def evaluate(self, chromosomes: Sequence[np.ndarray]) -> np.ndarray:
        n = len(chromosomes)
        if n == 0:
            return np.empty(0)
        t0 = time.perf_counter()
        X = np.stack([np.asarray(c) for c in chromosomes])
        slices = split_chunks(n, self.n_workers * self.chunks_per_worker)
        futures = [self._pool.submit(_evaluate_chunk, X[s]) for s in slices]
        results = [f.result() for f in futures]  # same order as the slices
        objectives = np.concatenate([obj for obj, _ in results])
        self.stats.add(n, time.perf_counter() - t0, [dt for _, dt in results])
        return objectives

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def __enter__(self) -> ProcessPoolEvaluator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _noop(x: np.ndarray) -> int:
    return int(x.shape[0])


def run_master_worker(
    problem: Problem,
    config: GAConfig | None = None,
    *,
    n_workers: int | None = None,
    evaluator: Evaluator | None = None,
    chunks_per_worker: int = 1,
) -> GAResult:
    """Run Model A. Pass either ``n_workers`` (local processes) or a ready ``evaluator``
    (e.g. ``HttpEvaluator``). The evaluator is closed only if this function created it."""
    if evaluator is not None:
        return evolve(problem, config, evaluator)
    with ProcessPoolEvaluator(
        problem, n_workers or mp.cpu_count(), chunks_per_worker=chunks_per_worker
    ) as ev:
        return evolve(problem, config, ev)
