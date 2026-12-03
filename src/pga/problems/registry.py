"""Build a Problem from a YAML/dict config (used by experiments/run.py)."""

from __future__ import annotations

from pathlib import Path

from pga.problems.base import Problem
from pga.problems.costly import CostlyProblem
from pga.problems.knapsack import Correlation, KnapsackProblem
from pga.problems.rastrigin import RastriginProblem
from pga.problems.tsp import TSPProblem
from pga.utils.seeding import make_rng

ROOT = Path(__file__).resolve().parents[3]


def _resolve(path: str | Path) -> Path:
    """Relative paths are tried from the cwd first, then from the repo root.

    FastAPI workers may be started from another directory, so they still find data/.
    """
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return ROOT / p


def build_problem(kind: str, params: dict | None = None) -> Problem:
    """Build a problem. ``params["eval_cost_ms"] > 0`` wraps it in ``CostlyProblem``."""
    params = dict(params or {})
    cost_ms = float(params.pop("eval_cost_ms", 0.0) or 0.0)
    problem = _build_plain(kind, params)
    return CostlyProblem(problem, cost_ms) if cost_ms > 0 else problem


def _build_plain(kind: str, params: dict) -> Problem:
    kind = kind.lower()
    if kind == "rastrigin":
        return RastriginProblem(n=int(params.get("n", 10)))
    if kind == "tsp":
        instance = params.get("instance", "berlin52")
        if instance == "random":
            n = int(params.get("n", 10))
            seed = int(params.get("instance_seed", 0))
            return TSPProblem.random_euclidean(n, make_rng(seed), name=f"euclid_{n}")
        path = _resolve(params.get("path", ROOT / "data" / "tsp" / f"{instance}.tsp"))
        if not path.is_file():
            raise FileNotFoundError(f"TSP instance not found: {path}")
        opt = params.get("known_optimum")
        return TSPProblem.from_tsplib(path, known_optimum=None if opt is None else float(opt))
    if kind == "knapsack":
        path = params.get("path")
        if path:
            return KnapsackProblem.from_file(_resolve(path))
        n = int(params.get("n", 20))
        seed = int(params.get("instance_seed", 0))
        corr = Correlation(params.get("correlation", "uncorrelated"))
        R = int(params.get("R", 100))
        return KnapsackProblem.from_generator(n, make_rng(seed), correlation=corr, R=R)
    raise ValueError(f"unknown problem {kind!r}; expected rastrigin, tsp, or knapsack")
