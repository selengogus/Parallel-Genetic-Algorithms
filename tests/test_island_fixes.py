from __future__ import annotations

import numpy as np
import pytest

from pga.core.ga import GAConfig
from pga.core.population import Population
from pga.parallel.island_mp import ( IslandConfig, choose_immigrants, run_island_multiprocessing, run_islands_serial, )
from pga.problems.rastrigin import RastriginProblem


def _ind(value: float) -> tuple[np.ndarray, float, float]:
    return (np.array([value]), value, -value)


def test_choose_immigrants_keeps_best_r():
    arrivals = [(2, [_ind(5.0), _ind(9.0)]), (0, [_ind(1.0), _ind(7.0)]), (1, [_ind(3.0)])]
    chosen = choose_immigrants(arrivals, 2)

    assert [c[1] for c in chosen] == [1.0, 3.0]


def test_choose_immigrants_does_not_depend_on_arrival_order():
    a = [(0, [_ind(2.0)]), (1, [_ind(2.0)]), (2, [_ind(4.0)])]
    b = list(reversed(a))
    ids = lambda xs: [id(x[0]) for x in xs]
    
    assert ids(choose_immigrants(a, 2)) == ids(choose_immigrants(b, 2))


def test_fully_connected_replaces_only_r_individuals():
    from pga.parallel.island_mp import _migrate_serial, topology_targets

    rng = np.random.default_rng(0)
    pops = []

    for i in range(8):
        objs = rng.random(5) + i
        pops.append(Population([np.array([o]) for o in objs], objs, -objs))

    adj = topology_targets("fully_connected", 8)
    after = _migrate_serial(pops, adj, rate=2)

    for before, now in zip(pops, after):
        kept = set(before.objectives.tolist()) & set(now.objectives.tolist())
        assert len(now) == 5
        assert len(kept) >= 3


@pytest.mark.parametrize("topology", ["ring", "fully_connected", "random"])
def test_process_equals_serial_for_every_topology(topology):
    problem = RastriginProblem(n=5)
    ga = GAConfig(population_size=24, generations=12, seed=3, elitism=1)
    cfg = IslandConfig(n_islands=4, migration_interval=3, migration_rate=2, topology=topology)

    serial = run_islands_serial(problem, ga, cfg).result
    first = run_island_multiprocessing(problem, ga, cfg).result
    second = run_island_multiprocessing(problem, ga, cfg).result

    assert first.best_objective == serial.best_objective == second.best_objective
    assert [h.best_objective for h in first.history] == [h.best_objective for h in serial.history]


def test_startup_time_reported_separately():
    problem = RastriginProblem(n=3)
    ga = GAConfig(population_size=8, generations=2, seed=1, elitism=1)
    cfg = IslandConfig(n_islands=2, migration_interval=1, migration_rate=1)

    res = run_island_multiprocessing(problem, ga, cfg).result
    
    assert res.timings["startup_seconds"] > 0
    assert res.wall_seconds >= 0


def test_replace_worst_population_type_unchanged():
    from pga.parallel.island_mp import replace_worst

    pop = Population([np.array([float(i)]) for i in range(4)], np.arange(4.0), -np.arange(4.0))
    out = replace_worst(pop, choose_immigrants([(0, [_ind(-1.0)])], 1))
    assert sorted(out.objectives.tolist()) == [-1.0, 0.0, 1.0, 2.0]
