"""Build a Problem from a YAML/dict config (used by experiments/run.py)."""

from __future__ import annotations

from pathlib import Path

from pga.problems.base import Problem
from pga.problems.knapsack import Correlation, KnapsackProblem
from pga.problems.rastrigin import RastriginProblem
from pga.problems.tsp import TSPProblem
from pga.utils.seeding import make_rng

ROOT = Path(__file__).resolve().parents[3]


def build_problem(kind: str, params: dict | None = None) -> Problem:
    params = dict(params or {})
    kind = kind.lower()
    if kind == "rastrigin":
        return RastriginProblem(n=int(params.get("n", 10)))
    if kind == "tsp":
        instance = params.get("instance", "berlin52")
        if instance == "random":
            n = int(params.get("n", 10))
            seed = int(params.get("instance_seed", 0))
            return TSPProblem.random_euclidean(n, make_rng(seed), name=f"euclid_{n}")
        path = Path(params.get("path", ROOT / "data" / "tsp" / f"{instance}.tsp"))
        if not path.is_file():
            raise FileNotFoundError(f"TSP instance not found: {path}")
        opt = params.get("known_optimum")
        return TSPProblem.from_tsplib(path, known_optimum=None if opt is None else float(opt))
    if kind == "knapsack":
        path = params.get("path")
        if path:
            return KnapsackProblem.from_file(path)
        n = int(params.get("n", 20))
        seed = int(params.get("instance_seed", 0))
        corr = Correlation(params.get("correlation", "uncorrelated"))
        R = int(params.get("R", 100))
        return KnapsackProblem.from_generator(n, make_rng(seed), correlation=corr, R=R)
    raise ValueError(f"unknown problem {kind!r}; expected rastrigin, tsp, or knapsack")
