"""Sequential GA: seeding, elitism, evaluation budget, logging."""

from __future__ import annotations

import numpy as np

from pga.core.ga import GAConfig, run_sequential
from pga.problems.knapsack import Correlation, KnapsackProblem
from pga.problems.rastrigin import RastriginProblem
from pga.problems.tsp import TSPProblem
from pga.utils.seeding import make_rng


def test_same_seed_same_result_rastrigin():
    problem = RastriginProblem(n=6)
    cfg = GAConfig(population_size=20, generations=8, seed=42, elitism=1)
    a = run_sequential(problem, cfg)
    b = run_sequential(problem, cfg)
    assert np.allclose(a.best_chromosome, b.best_chromosome)
    assert a.best_objective == b.best_objective
    assert a.n_evaluations == b.n_evaluations
    assert [h.best_objective for h in a.history] == [h.best_objective for h in b.history]


def test_different_seed_can_differ():
    problem = RastriginProblem(n=6)
    a = run_sequential(problem, GAConfig(population_size=16, generations=6, seed=1))
    b = run_sequential(problem, GAConfig(population_size=16, generations=6, seed=2))
    assert not np.allclose(a.best_chromosome, b.best_chromosome) or a.best_objective != b.best_objective


def test_elitism_never_worsens_best_fitness():
    problem = RastriginProblem(n=5)
    result = run_sequential(
        problem,
        GAConfig(population_size=24, generations=12, seed=0, elitism=2),
    )
    best = [h.best_fitness for h in result.history]
    for prev, cur in zip(best, best[1:]):
        assert cur >= prev - 1e-12


def test_evaluation_count_skips_elites():
    n, g, e = 18, 7, 2
    result = run_sequential(
        RastriginProblem(n=4),
        GAConfig(population_size=n, generations=g, seed=3, elitism=e),
    )
    # Initial N, then (N-e) offspring per generation.
    assert result.n_evaluations == n + g * (n - e)
    assert len(result.history) == g + 1
    assert result.history[0].generation == 0
    assert result.history[-1].generation == g


def test_invalid_elitism_rejected():
    try:
        GAConfig(population_size=10, elitism=10).validate()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_knapsack_population_stays_feasible():
    problem = KnapsackProblem.from_generator(20, make_rng(4), correlation=Correlation.UNCORRELATED)
    result = run_sequential(
        problem,
        GAConfig(population_size=16, generations=5, seed=4, mutation_prob=0.2, elitism=1),
    )
    for chrom in result.population.chromosomes:
        assert problem.is_feasible(chrom)


def test_tsp_population_stays_permutations():
    problem = TSPProblem.random_euclidean(8, make_rng(0), name="euclid8")
    result = run_sequential(
        problem,
        GAConfig(population_size=16, generations=5, seed=5, mutation_prob=0.4, elitism=1),
    )
    n = problem.dimension
    for chrom in result.population.chromosomes:
        assert sorted(chrom.tolist()) == list(range(n))
