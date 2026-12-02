"""Knapsack repair is always feasible; DP matches brute force on tiny instances."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from pga.problems.knapsack import (
    Correlation,
    KnapsackProblem,
    exact_optimum,
    generate_instance,
    repair_greedy,
)
from pga.utils.seeding import make_rng


@pytest.mark.parametrize("correlation", list(Correlation))
def test_repair_always_feasible(correlation: Correlation):
    rng = make_rng(7)
    inst = generate_instance(40, rng, correlation=correlation, R=80)
    problem = KnapsackProblem(inst)
    for _ in range(60):
        raw = rng.integers(0, 2, size=inst.n, dtype=np.int64)
        raw[0] = 1  # force some selections
        repaired = problem.repair(raw)
        assert problem.is_feasible(repaired)
        assert int(repaired @ inst.weights) <= inst.capacity
        assert set(np.unique(repaired)).issubset({0, 1})


def test_repair_does_not_add_items():
    values = np.array([10, 9, 8, 1], dtype=np.int64)
    weights = np.array([5, 5, 5, 5], dtype=np.int64)
    bits = np.array([1, 1, 1, 0], dtype=np.int64)
    repaired = repair_greedy(bits, values, weights, capacity=10)
    assert int(repaired.sum()) <= int(bits.sum())
    assert int(repaired @ weights) <= 10


def test_dp_matches_brute_force():
    rng = make_rng(2)
    inst = generate_instance(12, rng, correlation=Correlation.UNCORRELATED, R=20)
    brute = 0
    n = inst.n
    for mask in range(1 << n):
        total_w = 0
        total_v = 0
        ok = True
        for i in range(n):
            if mask & (1 << i):
                total_w += int(inst.weights[i])
                total_v += int(inst.values[i])
                if total_w > inst.capacity:
                    ok = False
                    break
        if ok:
            brute = max(brute, total_v)
    assert exact_optimum(inst.values, inst.weights, inst.capacity) == brute


def test_generate_instance_stores_optimum():
    inst = generate_instance(15, make_rng(0), correlation=Correlation.WEAKLY)
    assert inst.optimum == exact_optimum(inst.values, inst.weights, inst.capacity)


def test_all_ones_overweight_repaired():
    rng = make_rng(1)
    problem = KnapsackProblem.from_generator(25, rng, correlation=Correlation.STRONGLY)
    raw = np.ones(problem.dimension, dtype=np.int64)
    repaired = problem.repair(raw)
    assert problem.is_feasible(repaired)


def test_itertools_used_for_readability_on_tiny_brute():
    # Guard: 0/1 enumeration is 2^n; keep n tiny.
    values = np.array([6, 5, 4, 3, 2])
    weights = np.array([3, 2, 2, 2, 1])
    capacity = 5
    brute = max(
        (sum(values[i] for i in combo) if sum(weights[i] for i in combo) <= capacity else 0)
        for r in range(len(values) + 1)
        for combo in itertools.combinations(range(len(values)), r)
    )
    assert exact_optimum(values, weights, capacity) == brute
