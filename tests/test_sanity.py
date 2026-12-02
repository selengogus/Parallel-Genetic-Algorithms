"""Small-instance sanity: GA should beat random and approach known optima."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from pga.core.ga import GAConfig, run_sequential
from pga.problems.knapsack import Correlation, KnapsackProblem
from pga.problems.rastrigin import RastriginProblem
from pga.problems.tsp import BERLIN52_OPTIMUM, TSPProblem
from pga.utils.seeding import make_rng

ROOT = Path(__file__).resolve().parents[1]
BERLIN52 = ROOT / "data" / "tsp" / "berlin52.tsp"


def test_rastrigin_n10_near_origin():
    """README Phase 1: Rastrigin n=10 should reach a near-optimal value."""
    problem = RastriginProblem(n=10)
    result = run_sequential(
        problem,
        GAConfig(
            population_size=60,
            generations=80,
            crossover_prob=0.9,
            mutation_prob=0.12,
            tournament_size=3,
            elitism=2,
            seed=1,
        ),
    )
    # Random f is typically 100–200; optimum is 0. A working GA gets well below 15.
    assert result.best_objective < 15.0, result.best_objective
    assert result.history[-1].best_objective <= result.history[0].best_objective


def test_small_knapsack_hits_dp_optimum():
    problem = KnapsackProblem.from_generator(16, make_rng(0), correlation=Correlation.UNCORRELATED, R=50)
    assert problem.known_optimum is not None
    result = run_sequential(
        problem,
        GAConfig(
            population_size=40,
            generations=40,
            crossover_prob=0.9,
            mutation_prob=1.0 / problem.dimension,
            tournament_size=3,
            elitism=2,
            seed=1,
        ),
    )
    assert result.best_objective == problem.known_optimum


def test_tiny_tsp_matches_brute_force():
    rng = make_rng(1)
    problem = TSPProblem.random_euclidean(7, rng, box=20.0, name="euclid7")
    n = problem.dimension
    best = float("inf")
    for rest in itertools.permutations(range(1, n)):
        tour = (0, *rest)
        cost = 0.0
        for i in range(n):
            cost += float(problem.dist[tour[i], tour[(i + 1) % n]])
        if cost < best:
            best = cost
    result = run_sequential(
        problem,
        GAConfig(
            population_size=40,
            generations=50,
            crossover_prob=1.0,
            mutation_prob=0.3,
            tournament_size=3,
            elitism=2,
            seed=2,
        ),
    )
    assert result.best_objective == best


def test_berlin52_improves_and_beats_loose_gap():
    """README Phase 1 mentions berlin52 (opt 7542). We require improvement, not the TSPLIB opt."""
    assert BERLIN52.is_file()
    problem = TSPProblem.from_tsplib(BERLIN52)
    assert problem.known_optimum == BERLIN52_OPTIMUM
    cfg = GAConfig(
        population_size=50,
        generations=40,
        crossover_prob=0.9,
        mutation_prob=0.3,
        tournament_size=3,
        elitism=2,
        seed=1,
    )
    result = run_sequential(problem, cfg)
    initial = result.history[0].best_objective
    assert result.best_objective <= initial
    # Random berlin52 tours are typically ~20k–25k. A short GA should break 18k.
    assert result.best_objective < 18000, result.best_objective
    # Chromosome is a valid tour.
    assert sorted(result.best_chromosome.tolist()) == list(range(52))


def test_rastrigin_origin_is_zero():
    problem = RastriginProblem(n=10)
    assert problem.evaluate(np.zeros(10)) == 0.0
