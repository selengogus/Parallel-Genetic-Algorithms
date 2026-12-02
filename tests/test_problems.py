"""Problem interface: encodings, evaluation, TSPLIB parse, registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pga.problems.base import Encoding
from pga.problems.knapsack import Correlation, KnapsackInstance, KnapsackProblem, generate_instance
from pga.problems.rastrigin import RastriginProblem
from pga.problems.registry import build_problem
from pga.problems.tsp import BERLIN52_OPTIMUM, TSPProblem, parse_tsplib
from pga.utils.seeding import make_rng

ROOT = Path(__file__).resolve().parents[1]


def test_rastrigin_vectorised_matches_scalar():
    problem = RastriginProblem(n=5)
    rng = make_rng(0)
    xs = [problem.random_solution(rng) for _ in range(7)]
    batch = problem.evaluate_many(xs)
    scalar = np.array([problem.evaluate(x) for x in xs])
    assert np.allclose(batch, scalar)


def test_tsp_parse_berlin52():
    path = ROOT / "data" / "tsp" / "berlin52.tsp"
    name, coords = parse_tsplib(path)
    assert name == "berlin52"
    assert coords.shape == (52, 2)
    problem = TSPProblem.from_tsplib(path)
    assert problem.dimension == 52
    assert problem.encoding is Encoding.PERMUTATION
    assert problem.known_optimum == BERLIN52_OPTIMUM
    tour = np.arange(52)
    length = problem.evaluate(tour)
    assert length > 0
    # A closed tour equals the reverse tour.
    assert problem.evaluate(tour[::-1]) == length


def test_knapsack_roundtrip_json(tmp_path: Path):
    inst = generate_instance(10, make_rng(3), correlation=Correlation.WEAKLY)
    path = tmp_path / "k.json"
    inst.save(path)
    loaded = KnapsackInstance.load(path)
    problem = KnapsackProblem(loaded)
    assert problem.dimension == 10
    assert problem.maximize is True
    x = problem.random_solution(make_rng(1))
    assert problem.is_feasible(x)


def test_registry_builds_three_encodings():
    r = build_problem("rastrigin", {"n": 4})
    t = build_problem("tsp", {"instance": "random", "n": 6, "instance_seed": 0})
    k = build_problem("knapsack", {"n": 8, "instance_seed": 0, "correlation": "strongly"})
    assert r.encoding is Encoding.REAL
    assert t.encoding is Encoding.PERMUTATION
    assert k.encoding is Encoding.BINARY
