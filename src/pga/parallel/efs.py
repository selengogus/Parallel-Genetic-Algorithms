from __future__ import annotations

import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from typing import Protocol

import numpy as np

from pga.core.evaluation import SerialEvaluator
from pga.core.ga import GAConfig, GAResult, _record, initialize_population, step_generation
from pga.core.population import Population
from pga.problems.base import Encoding, Problem
from pga.utils.seeding import make_rng
from pga.utils.timing import Timer

ROLES = ("fast", "slow")

@dataclass
class EFSConfig:
    """EFS parameters. each GA has its own rate"""

    fast_mutation: float = 0.9  # μ_fast
    slow_mutation: float = 0.1  # μ_slow
    sub_generations: int = 10  # G_in

    def validate(self, ga: GAConfig) -> None:
        for name in ("fast_mutation", "slow_mutation"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.fast_mutation < self.slow_mutation:
            raise ValueError("fast_mutation must be >= slow_mutation")
        if self.sub_generations < 1:
            raise ValueError("sub_generations G_in must be >= 1")
        ga.validate()

    def as_dict(self) -> dict:
        return asdict(self)


def sub_generation_plan(generations: int, sub_generations: int) -> list[int]:
    g, k = int(generations), int(sub_generations)
    if g <= 0:
        return []
    plan = [k] * (g // k)
    if g % k:
        plan.append(g % k)
    return plan


def call_seed(run_seed: int, sub_generation: int, role: str) -> int:
    """seed for one call to the fast or slow worker"""
    ss = np.random.SeedSequence([int(run_seed), int(sub_generation), ROLES.index(role)])
    return int(ss.generate_state(1)[0])


# WORKER SIDE
def evolve_from(
    problem: Problem,
    population: Population,
    config: GAConfig,
    generations: int,
    seed: int,
) -> tuple[Population, int, float]:
    """returns (final population, evaluations done, compute seconds)"""
    t0 = time.perf_counter()
    rng = make_rng(seed)
    evaluator = SerialEvaluator(problem)
    pop = population.copy()
    n_eval = 0
    for _ in range(int(generations)):
        pop, n_new, _ = step_generation(problem, pop, config, rng, evaluator)
        n_eval += n_new
    return pop, n_eval, time.perf_counter() - t0


def population_from_arrays(problem: Problem, chromosomes, objectives) -> Population:
    """rebuild a Population from plain arrays/lists"""
    dtype = float if problem.encoding is Encoding.REAL else np.int64
    X = np.asarray(chromosomes, dtype=float)
    X = X if dtype is float else np.rint(X).astype(np.int64)
    objs = np.asarray(objectives, dtype=float)
    return Population([row.copy() for row in X], objs, problem.fitness_many(objs))


def merge_top_n(problem: Problem, fast: Population, slow: Population, n: int) -> tuple[Population, int]:
    """keep the ``n`` fittest of ``fast ∪nion slow``. Returns (population, how many came from fast)"""

    chroms = list(fast.chromosomes) + list(slow.chromosomes)
    objs = np.concatenate([fast.objectives, slow.objectives])
    fits = np.concatenate([fast.fitnesses, slow.fitnesses])
    order = np.argsort(-fits, kind="stable")[: int(n)]
    merged = Population([chroms[int(i)].copy() for i in order], objs[order].copy(), fits[order].copy())
    return merged, int((order < len(fast)).sum())


# BACKENDS
@dataclass
class SideResult:
    population: Population
    n_evaluations: int
    compute_seconds: float


class FastSlowPair(Protocol):
    def run(
        self, population: Population, fast_cfg: GAConfig, slow_cfg: GAConfig, generations: int,
        fast_seed: int, slow_seed: int,
    ) -> tuple[SideResult, SideResult]: ...

    def close(self) -> None: ...


class SerialPair:
    """both GAs in this process, one after the other"""

    def __init__(self, problem: Problem) -> None:
        self.problem = problem

    def run(self, population, fast_cfg, slow_cfg, generations, fast_seed, slow_seed):
        out = []
        for cfg, seed in ((fast_cfg, fast_seed), (slow_cfg, slow_seed)):
            pop, n, dt = evolve_from(self.problem, population, cfg, generations, seed)
            out.append(SideResult(pop, n, dt))
        return out[0], out[1]

    def close(self) -> None:
        pass


_WORKER_PROBLEM: Problem | None = None


def _init_worker(problem: Problem) -> None:
    global _WORKER_PROBLEM
    _WORKER_PROBLEM = problem


def _evolve_task(chromosomes: np.ndarray, objectives: np.ndarray, cfg: GAConfig, generations: int, seed: int):
    assert _WORKER_PROBLEM is not None, "worker not initialised"
    pop = population_from_arrays(_WORKER_PROBLEM, chromosomes, objectives)
    out, n, dt = evolve_from(_WORKER_PROBLEM, pop, cfg, generations, seed)
    return np.stack(out.chromosomes), out.objectives, n, dt


def _noop() -> int:
    return 0


class ProcessPair:
    """one local process for the fast GA and one for the slow"""

    def __init__(self, problem: Problem, *, start_method: str | None = None) -> None:
        self.problem = problem
        ctx = mp.get_context(start_method) if start_method else None
        self._pool = ProcessPoolExecutor(max_workers=2, mp_context=ctx, initializer=_init_worker, initargs=(problem,))
        for f in [self._pool.submit(_noop) for _ in range(4)]:  # start both processes now (not timed)
            f.result()

    def run(self, population, fast_cfg, slow_cfg, generations, fast_seed, slow_seed):
        X = np.stack(population.chromosomes)
        futures = [
            self._pool.submit(_evolve_task, X, population.objectives, cfg, generations, seed)
            for cfg, seed in ((fast_cfg, fast_seed), (slow_cfg, slow_seed))
        ]
        sides = []
        for f in futures:
            chroms, objs, n, dt = f.result()
            sides.append(SideResult(population_from_arrays(self.problem, chroms, objs), n, dt))
        return sides[0], sides[1]

    def close(self) -> None:
        self._pool.shutdown(wait=True)


# MASTER
@dataclass
class EFSResult:
    result: GAResult
    fast_share: list[float] = field(default_factory=list)  #share of merged N from fast
    best_from: list[str] = field(default_factory=list)


def run_efs(problem: Problem, config: GAConfig, efs: EFSConfig, pair: FastSlowPair | None = None) -> EFSResult:

    efs.validate(config)
    own_pair = pair is None
    pair = pair or SerialPair(problem)
    fast_cfg = replace(config, mutation_prob=efs.fast_mutation)
    slow_cfg = replace(config, mutation_prob=efs.slow_mutation)
    n = config.population_size

    timer = Timer().start()
    t0 = time.perf_counter()
    pop = initialize_population(problem, config, make_rng(config.seed))
    init_seconds = time.perf_counter() - t0
    n_eval = n
    generation = 0
    history = [_record(0, pop, n_eval)]
    critical = fast_total = slow_total = merge_total = 0.0
    fast_share: list[float] = []
    best_from: list[str] = []

    try:
        for i, k in enumerate(sub_generation_plan(config.generations, efs.sub_generations)):
            fast, slow = pair.run(
                pop, fast_cfg, slow_cfg, k, call_seed(config.seed, i, "fast"), call_seed(config.seed, i, "slow")
            )
            t_merge = time.perf_counter()
            pop, from_fast = merge_top_n(problem, fast.population, slow.population, n)
            merge_total += time.perf_counter() - t_merge

            critical += max(fast.compute_seconds, slow.compute_seconds)
            fast_total += fast.compute_seconds
            slow_total += slow.compute_seconds
            n_eval += fast.n_evaluations + slow.n_evaluations
            generation += k
            history.append(_record(generation, pop, n_eval))
            fast_share.append(from_fast / n)
            best_from.append("fast" if fast.population.best_fitness() >= slow.population.best_fitness() else "slow")
    finally:
        if own_pair:
            pair.close()

    total = timer.elapsed
    timings = {
        "total_seconds": total,
        "init_seconds": init_seconds,
        "critical_compute_seconds": critical,
        "fast_compute_seconds": fast_total,
        "slow_compute_seconds": slow_total,
        "merge_seconds": merge_total,
        "overhead_seconds": max(0.0, total - init_seconds - critical - merge_total),
        "sub_generations": len(fast_share),
    }
    result = GAResult(
        best_chromosome=pop.best_chromosome().copy(),
        best_objective=pop.best_objective(),
        best_fitness=pop.best_fitness(),
        history=history,
        n_evaluations=n_eval,
        wall_seconds=total,
        config=config,
        problem_name=problem.name,
        seed=config.seed,
        population=pop,
        timings=timings,
    )
    return EFSResult(result=result, fast_share=fast_share, best_from=best_from)


def run_efs_process(problem: Problem, config: GAConfig, efs: EFSConfig, *, start_method: str | None = None) -> EFSResult:
    """EFS with the fast and slow GA in two local processes"""
    efs.validate(config)
    pair = ProcessPair(problem, start_method=start_method)
    try:
        return run_efs(problem, config, efs, pair)
    finally:
        pair.close()


def equal_budget_generations(standard_generations: int, n: int, elitism: int) -> int:
    """EFS generations per GA that match a standard GA's evaluation count with the same N"""
    return int(math.ceil(standard_generations / 2))
