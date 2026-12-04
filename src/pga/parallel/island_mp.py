"""Model B — island (coarse-grained) GA, multiprocessing (README §2.3 / Phase 3).

The global population of size ``N`` is split into ``p`` islands of size ``N/p``.
Each island is a sequential GA on its own process. Every ``M`` generations,
islands **migrate** synchronously:

* topology ``T``: ring, fully_connected, or random (random rotation that epoch)
* rate ``r``: send the best ``r`` individuals to each neighbour
* policy: replace the worst received-count individuals on the destination
* ``M = None`` / ``inf``: no migration — islands are independent GAs
  (README Phase 3 verify: same seed + island size ⇒ same as ``run_sequential``)

Queues: one inbound ``multiprocessing.Queue`` per island. A ``Barrier`` keeps
the exchange synchronous. MPI (``island_mpi.py``) stays a stub; FastAPI is the
course multi-machine path for master–worker, not required here.
"""

from __future__ import annotations

import math
import multiprocessing as mp
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from pga.core.evaluation import SerialEvaluator
from pga.core.ga import GAConfig, GAResult, initialize_population, step_generation
from pga.core.population import Population
from pga.problems.base import Problem
from pga.utils.logging import GenerationRecord
from pga.utils.seeding import make_rng
from pga.utils.timing import Timer

TOPOLOGIES = ("ring", "fully_connected", "random")


def island_seed(run_seed: int, island_id: int) -> int:
    """Deterministic per-island seed (README: fixed seed per run and per island)."""
    return (int(run_seed) + 1) * 1_000_003 + int(island_id)


def parse_migration_interval(value: object) -> int | None:
    """``None``, ``inf``, ``0`` or negative ⇒ no migration (M = ∞)."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"inf", "infinity", "none", ""}:
        return None
    if isinstance(value, float) and (math.isinf(value) or value <= 0):
        return None
    m = int(value)
    return None if m <= 0 else m


@dataclass
class IslandConfig:
    """README §2.3 Model B parameters."""

    n_islands: int = 4  # p
    migration_interval: int | None = 10  # M; None = no migration
    migration_rate: int = 2  # r
    topology: str = "ring"  # ring | fully_connected | random
    policy: str = "best_replace_worst"

    def validate(self, population_size: int) -> None:
        if self.n_islands < 1:
            raise ValueError("n_islands p must be >= 1")
        if population_size < 2 * self.n_islands:
            raise ValueError("population_size N must be >= 2p so each island has size >= 2")
        if population_size % self.n_islands != 0:
            raise ValueError("population_size N must be divisible by n_islands p")
        if self.topology not in TOPOLOGIES:
            raise ValueError(f"topology must be one of {TOPOLOGIES}")
        if self.policy != "best_replace_worst":
            raise ValueError("only policy 'best_replace_worst' is implemented")
        if self.migration_rate < 1:
            raise ValueError("migration_rate r must be >= 1")
        island_n = population_size // self.n_islands
        if self.migration_interval is not None and self.migration_rate >= island_n:
            raise ValueError("migration_rate r must be < island size N/p")


@dataclass
class IslandGAResult:
    """Global best plus one ``GAResult`` per island (needed for the M=∞ check)."""

    result: GAResult
    islands: list[GAResult]
    island_config: IslandConfig
    island_size: int


def topology_targets(
    topology: str,
    n_islands: int,
    *,
    epoch: int = 0,
    run_seed: int = 0,
) -> list[list[int]]:
    """Where island ``i`` sends migrants this epoch. ``adj[i]`` = destination ids."""
    p = int(n_islands)
    if p <= 1:
        return [[] for _ in range(p)]
    if topology == "ring":
        return [[(i + 1) % p] for i in range(p)]
    if topology == "fully_connected":
        return [[j for j in range(p) if j != i] for i in range(p)]
    if topology == "random":
        rng = make_rng(int(run_seed) + 10_007 * (int(epoch) + 1))
        shift = int(rng.integers(1, p))
        return [[(i + shift) % p] for i in range(p)]
    raise ValueError(f"unknown topology {topology!r}")


def inbound_counts(adj: Sequence[Sequence[int]]) -> list[int]:
    counts = [0] * len(adj)
    for src, dests in enumerate(adj):
        for d in dests:
            counts[int(d)] += 1
    return counts


def select_emigrants(pop: Population, r: int) -> list[tuple[np.ndarray, float, float]]:
    """Best ``r`` individuals as ``(chromosome, objective, fitness)`` copies."""
    r = min(int(r), len(pop))
    if r <= 0:
        return []
    idx = np.argpartition(pop.fitnesses, -r)[-r:]
    idx = idx[np.argsort(pop.fitnesses[idx])[::-1]]
    return [
        (pop.chromosomes[int(i)].copy(), float(pop.objectives[int(i)]), float(pop.fitnesses[int(i)]))
        for i in idx
    ]


def replace_worst(pop: Population, immigrants: Sequence[tuple[np.ndarray, float, float]]) -> Population:
    """Replace the worst ``len(immigrants)`` individuals (capped at population size)."""
    if not immigrants:
        return pop
    n_imp = min(len(immigrants), len(pop))
    worst = np.argpartition(pop.fitnesses, n_imp - 1)[:n_imp]
    chroms = [c.copy() for c in pop.chromosomes]
    obj = pop.objectives.copy()
    fit = pop.fitnesses.copy()
    for k, idx in enumerate(worst):
        chrom, o, f = immigrants[k]
        chroms[int(idx)] = np.asarray(chrom).copy()
        obj[int(idx)] = float(o)
        fit[int(idx)] = float(f)
    return Population(chroms, obj, fit)


def _record(generation: int, pop: Population, n_evaluations: int) -> GenerationRecord:
    return GenerationRecord(
        generation=generation,
        best_fitness=float(pop.fitnesses.max()),
        mean_fitness=float(pop.fitnesses.mean()),
        best_objective=float(pop.objectives[pop.best_index]),
        mean_objective=float(pop.objectives.mean()),
        n_evaluations=n_evaluations,
    )


def _finish_result(
    problem: Problem,
    cfg: GAConfig,
    pop: Population,
    history: list[GenerationRecord],
    n_eval: int,
    wall: float,
    extra_timings: dict | None = None,
) -> GAResult:
    return GAResult(
        best_chromosome=pop.best_chromosome().copy(),
        best_objective=pop.best_objective(),
        best_fitness=pop.best_fitness(),
        history=history,
        n_evaluations=n_eval,
        wall_seconds=wall,
        config=cfg,
        problem_name=problem.name,
        seed=cfg.seed,
        population=pop,
        timings=dict(extra_timings or {}),
    )


def _should_migrate(generation: int, interval: int | None, generations: int) -> bool:
    if interval is None:
        return False
    return generation % interval == 0 and generation < generations


def _migrate_serial(
    pops: list[Population],
    adj: list[list[int]],
    rate: int,
) -> list[Population]:
    outgoing = [select_emigrants(pop, rate) for pop in pops]
    buckets: list[list[tuple[np.ndarray, float, float]]] = [[] for _ in pops]
    for src, dests in enumerate(adj):
        for d in dests:
            buckets[int(d)].extend(outgoing[src])
    return [replace_worst(pop, buckets[i]) for i, pop in enumerate(pops)]


def run_islands_serial(
    problem: Problem,
    ga_config: GAConfig,
    island_config: IslandConfig,
) -> IslandGAResult:
    """Same search dynamics as the process version, in one process (for tests)."""
    island_config.validate(ga_config.population_size)
    p = island_config.n_islands
    island_n = ga_config.population_size // p
    timer = Timer().start()
    states: list[tuple[Population, np.random.Generator, SerialEvaluator, list[GenerationRecord], int, GAConfig]] = []
    for i in range(p):
        seed = island_seed(ga_config.seed, i)
        icfg = replace(ga_config, population_size=island_n, seed=seed)
        icfg.validate()
        rng = make_rng(seed)
        ev = SerialEvaluator(problem)
        pop = initialize_population(problem, icfg, rng, ev)
        hist = [_record(0, pop, island_n)]
        states.append((pop, rng, ev, hist, island_n, icfg))

    epoch = 0
    for g in range(1, ga_config.generations + 1):
        next_states = []
        for pop, rng, ev, hist, n_eval, icfg in states:
            pop, n_new, _ = step_generation(problem, pop, icfg, rng, ev)
            n_eval += n_new
            next_states.append((pop, rng, ev, hist, n_eval, icfg))
        states = next_states
        if _should_migrate(g, island_config.migration_interval, ga_config.generations):
            adj = topology_targets(
                island_config.topology, p, epoch=epoch, run_seed=ga_config.seed
            )
            pops = [s[0] for s in states]
            pops = _migrate_serial(pops, adj, island_config.migration_rate)
            states = [
                (pops[i], states[i][1], states[i][2], states[i][3], states[i][4], states[i][5])
                for i in range(p)
            ]
            epoch += 1
        states = [
            (pop, rng, ev, hist + [_record(g, pop, n_eval)], n_eval, icfg)
            for pop, rng, ev, hist, n_eval, icfg in states
        ]

    wall = timer.elapsed
    islands = [
        _finish_result(problem, icfg, pop, hist, n_eval, wall)
        for pop, rng, ev, hist, n_eval, icfg in states
    ]
    return _combine(problem, ga_config, island_config, island_n, islands, wall)


def _combine(
    problem: Problem,
    ga_config: GAConfig,
    island_config: IslandConfig,
    island_size: int,
    islands: list[GAResult],
    wall: float,
) -> IslandGAResult:
    best = max(islands, key=lambda r: r.best_fitness)
    n_eval = sum(r.n_evaluations for r in islands)
    history = []
    n_gen = ga_config.generations
    for g in range(n_gen + 1):
        fits = [isl.history[g].best_fitness for isl in islands]
        objs = [isl.history[g].best_objective for isl in islands]
        winner = int(np.argmax(fits))
        history.append(
            GenerationRecord(
                generation=g,
                best_fitness=fits[winner],
                mean_fitness=float(np.mean([isl.history[g].mean_fitness for isl in islands])),
                best_objective=objs[winner],
                mean_objective=float(np.mean([isl.history[g].mean_objective for isl in islands])),
                n_evaluations=sum(isl.history[g].n_evaluations for isl in islands),
            )
        )
    result = GAResult(
        best_chromosome=best.best_chromosome.copy(),
        best_objective=best.best_objective,
        best_fitness=best.best_fitness,
        history=history,
        n_evaluations=n_eval,
        wall_seconds=wall,
        config=ga_config,
        problem_name=problem.name,
        seed=ga_config.seed,
        population=best.population.copy(),
        timings={
            "model": "island",
            "n_islands": island_config.n_islands,
            "island_size": island_size,
            "topology": island_config.topology,
            "migration_interval": island_config.migration_interval,
            "migration_rate": island_config.migration_rate,
            "per_island_best_objective": [isl.best_objective for isl in islands],
        },
    )
    return IslandGAResult(
        result=result,
        islands=islands,
        island_config=island_config,
        island_size=island_size,
    )


def _island_worker(payload: dict) -> None:
    """Child process: evolve one island, pause at migration epochs, put result."""
    problem: Problem = payload["problem"]
    icfg: GAConfig = payload["island_ga"]
    island_cfg: IslandConfig = payload["island_cfg"]
    island_id: int = payload["island_id"]
    in_q: mp.Queue = payload["in_q"]
    out_qs: list = payload["out_qs"]
    barrier: mp.Barrier = payload["barrier"]
    result_q: mp.Queue = payload["result_q"]
    run_seed: int = payload["run_seed"]
    generations: int = payload["generations"]

    rng = make_rng(icfg.seed)
    evaluator = SerialEvaluator(problem)
    pop = initialize_population(problem, icfg, rng, evaluator)
    n_eval = icfg.population_size
    history = [_record(0, pop, n_eval)]
    epoch = 0
    p = island_cfg.n_islands

    try:
        for g in range(1, generations + 1):
            pop, n_new, _ = step_generation(problem, pop, icfg, rng, evaluator)
            n_eval += n_new
            if _should_migrate(g, island_cfg.migration_interval, generations):
                adj = topology_targets(
                    island_cfg.topology, p, epoch=epoch, run_seed=run_seed
                )
                emigrants = select_emigrants(pop, island_cfg.migration_rate)
                for dest in adj[island_id]:
                    out_qs[int(dest)].put(emigrants)
                barrier.wait()
                incoming: list[tuple[np.ndarray, float, float]] = []
                for _ in range(inbound_counts(adj)[island_id]):
                    incoming.extend(in_q.get())
                pop = replace_worst(pop, incoming)
                barrier.wait()
                epoch += 1
            history.append(_record(g, pop, n_eval))
        result_q.put(
            _finish_result(problem, icfg, pop, history, n_eval, 0.0)
        )
    except Exception as exc:  # pragma: no cover - re-raised via queue
        result_q.put(exc)


def run_island_multiprocessing(
    problem: Problem,
    ga_config: GAConfig | None = None,
    island_config: IslandConfig | None = None,
    *,
    start_method: str | None = "spawn",
) -> IslandGAResult:
    """One OS process per island; queues + barrier for synchronous migration."""
    cfg = ga_config or GAConfig()
    icfg = island_config or IslandConfig()
    icfg.migration_interval = parse_migration_interval(icfg.migration_interval)
    cfg.validate()
    icfg.validate(cfg.population_size)

    if icfg.n_islands == 1:
        island_ga = replace(cfg, population_size=cfg.population_size, seed=island_seed(cfg.seed, 0))
        from pga.core.ga import run_sequential

        one = run_sequential(problem, island_ga)
        return _combine(problem, cfg, icfg, cfg.population_size, [one], one.wall_seconds)

    ctx = mp.get_context(start_method) if start_method else mp.get_context()
    p = icfg.n_islands
    island_n = cfg.population_size // p
    in_qs = [ctx.Queue() for _ in range(p)]
    barrier = ctx.Barrier(p)
    result_q = ctx.Queue()
    timer = Timer().start()
    procs: list[mp.Process] = []
    for i in range(p):
        island_ga = replace(cfg, population_size=island_n, seed=island_seed(cfg.seed, i))
        payload = {
            "problem": problem,
            "island_ga": island_ga,
            "island_cfg": icfg,
            "island_id": i,
            "in_q": in_qs[i],
            "out_qs": in_qs,
            "barrier": barrier,
            "result_q": result_q,
            "run_seed": cfg.seed,
            "generations": cfg.generations,
        }
        proc = ctx.Process(target=_island_worker, args=(payload,), name=f"island-{i}")
        procs.append(proc)
        proc.start()

    islands: list[GAResult] = []
    errors: list[BaseException] = []
    for _ in range(p):
        item = result_q.get()
        if isinstance(item, BaseException):
            errors.append(item)
        else:
            islands.append(item)
    for proc in procs:
        proc.join()
    if errors:
        raise errors[0]
    islands.sort(key=lambda r: r.seed)
    wall = timer.elapsed
    for isl in islands:
        isl.wall_seconds = wall
    return _combine(problem, cfg, icfg, island_n, islands, wall)
