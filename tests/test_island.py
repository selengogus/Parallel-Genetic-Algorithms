"""Island model (Phase 3): topologies, migration policy, M=∞ independence."""

from __future__ import annotations

import numpy as np

from pga.core.ga import GAConfig, run_sequential
from pga.core.population import Population
from pga.parallel.island_mp import (
    IslandConfig,
    inbound_counts,
    island_seed,
    parse_migration_interval,
    replace_worst,
    run_island_multiprocessing,
    run_islands_serial,
    select_emigrants,
    topology_targets,
)
from pga.problems.rastrigin import RastriginProblem


def _tiny_ga(**kwargs) -> GAConfig:
    base = dict(
        population_size=16,
        generations=4,
        crossover_prob=0.9,
        mutation_prob=0.1,
        tournament_size=2,
        elitism=1,
        seed=3,
    )
    base.update(kwargs)
    return GAConfig(**base)


def test_parse_migration_interval_inf():
    assert parse_migration_interval(None) is None
    assert parse_migration_interval("inf") is None
    assert parse_migration_interval(float("inf")) is None
    assert parse_migration_interval(0) is None
    assert parse_migration_interval(10) == 10


def test_ring_and_fully_connected_targets():
    ring = topology_targets("ring", 4)
    assert ring == [[1], [2], [3], [0]]
    fc = topology_targets("fully_connected", 3)
    assert fc[0] == [1, 2]
    assert inbound_counts(ring) == [1, 1, 1, 1]
    assert inbound_counts(fc) == [2, 2, 2]


def test_random_topology_is_derangement_rotation():
    adj = topology_targets("random", 5, epoch=2, run_seed=0)
    dests = [row[0] for row in adj]
    assert len(set(dests)) == 5
    assert all(dests[i] != i for i in range(5))
    assert topology_targets("random", 5, epoch=2, run_seed=0) == adj


def test_select_best_replace_worst():
    chroms = [np.array([i]) for i in range(4)]
    pop = Population(chroms, objectives=np.array([1.0, 4.0, 2.0, 0.0]), fitnesses=np.array([1.0, 4.0, 2.0, 0.0]))
    emi = select_emigrants(pop, 2)
    assert [float(e[1]) for e in emi] == [4.0, 2.0]
    immigrant = (np.array([99]), 9.0, 9.0)
    out = replace_worst(pop, [immigrant])
    assert 9.0 in out.fitnesses
    assert 0.0 not in out.fitnesses  # worst dropped


def test_no_migration_matches_independent_sequential():
    """README: M = ∞ ⇒ each island is an independent GA with its island seed."""
    problem = RastriginProblem(n=4)
    ga = _tiny_ga(population_size=16, generations=5, seed=7)
    islands = IslandConfig(n_islands=2, migration_interval=None, migration_rate=1, topology="ring")
    bundled = run_islands_serial(problem, ga, islands)
    for i, isl in enumerate(bundled.islands):
        seq = run_sequential(
            problem,
            GAConfig(
                population_size=8,
                generations=5,
                crossover_prob=ga.crossover_prob,
                mutation_prob=ga.mutation_prob,
                tournament_size=ga.tournament_size,
                elitism=ga.elitism,
                seed=island_seed(7, i),
            ),
        )
        assert np.allclose(isl.best_chromosome, seq.best_chromosome)
        assert isl.best_objective == seq.best_objective
        assert [h.best_objective for h in isl.history] == [h.best_objective for h in seq.history]


def test_no_migration_multiprocessing_matches_serial():
    problem = RastriginProblem(n=4)
    ga = _tiny_ga(population_size=12, generations=3, seed=11)
    cfg = IslandConfig(n_islands=2, migration_interval=None, migration_rate=1)
    serial = run_islands_serial(problem, ga, cfg)
    mp_run = run_island_multiprocessing(problem, ga, cfg)
    for a, b in zip(serial.islands, mp_run.islands, strict=True):
        assert np.allclose(a.best_chromosome, b.best_chromosome)
        assert a.best_objective == b.best_objective


def test_ring_migration_copies_best_to_neighbour():
    problem = RastriginProblem(n=3)
    ga = _tiny_ga(population_size=12, generations=2, seed=1)
    cfg = IslandConfig(n_islands=2, migration_interval=1, migration_rate=1, topology="ring")
    with_mig = run_islands_serial(problem, ga, cfg)
    no_mig = run_islands_serial(
        problem, ga, IslandConfig(n_islands=2, migration_interval=None, migration_rate=1, topology="ring")
    )
    # Migration at g=1 changes at least one island relative to isolated runs.
    changed = any(
        not np.allclose(a.best_chromosome, b.best_chromosome) or a.best_objective != b.best_objective
        for a, b in zip(with_mig.islands, no_mig.islands, strict=True)
    )
    assert changed


def test_multiprocessing_ring_migration_runs():
    problem = RastriginProblem(n=3)
    ga = _tiny_ga(population_size=12, generations=2, seed=4)
    cfg = IslandConfig(n_islands=2, migration_interval=1, migration_rate=1, topology="ring")
    result = run_island_multiprocessing(problem, ga, cfg)
    assert len(result.islands) == 2
    assert result.result.n_evaluations == sum(isl.n_evaluations for isl in result.islands)
    for isl in result.islands:
        assert isl.best_chromosome.shape == (3,)
        assert np.all(np.isfinite(isl.best_chromosome))
