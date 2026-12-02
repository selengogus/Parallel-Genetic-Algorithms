"""0/1 Knapsack (binary encoding, constrained). README §3 Problem 3.

    maximise  f(x) = Σ v_i x_i
    s.t.      Σ w_i x_i ≤ W,  x_i ∈ {0, 1}

Infeasible chromosomes are **repaired** by dropping items with the lowest
value/weight ratio until the weight constraint holds (README §3).
Instances follow Pisinger's uncorrelated / weakly / strongly correlated generators.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from pga.core.operators import bit_flip_mutate, one_point_crossover
from pga.problems.base import Encoding, Problem


class Correlation(str, Enum):
    UNCORRELATED = "uncorrelated"
    WEAKLY = "weakly"
    STRONGLY = "strongly"


@dataclass(frozen=True, slots=True)
class KnapsackInstance:
    values: np.ndarray
    weights: np.ndarray
    capacity: int
    correlation: Correlation
    optimum: int | None = None
    name: str = "knapsack"

    @property
    def n(self) -> int:
        return int(self.values.size)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "correlation": self.correlation.value,
            "capacity": int(self.capacity),
            "values": self.values.astype(int).tolist(),
            "weights": self.weights.astype(int).tolist(),
            "optimum": None if self.optimum is None else int(self.optimum),
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict) -> KnapsackInstance:
        return cls(
            values=np.asarray(data["values"], dtype=np.int64),
            weights=np.asarray(data["weights"], dtype=np.int64),
            capacity=int(data["capacity"]),
            correlation=Correlation(data.get("correlation", "uncorrelated")),
            optimum=None if data.get("optimum") is None else int(data["optimum"]),
            name=str(data.get("name", "knapsack")),
        )

    @classmethod
    def load(cls, path: str | Path) -> KnapsackInstance:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def exact_optimum(values: np.ndarray, weights: np.ndarray, capacity: int) -> int:
    """Classic 1-D DP for 0/1 knapsack. Returns the optimal total value."""
    v = np.asarray(values, dtype=np.int64)
    w = np.asarray(weights, dtype=np.int64)
    cap = int(capacity)
    dp = np.zeros(cap + 1, dtype=np.int64)
    for vi, wi in zip(v, w, strict=True):
        if wi > cap or wi < 0:
            continue
        dp[wi:] = np.maximum(dp[wi:], dp[: cap + 1 - wi] + vi)
    return int(dp[cap])


def generate_instance(
    n: int,
    rng: np.random.Generator,
    *,
    correlation: Correlation = Correlation.UNCORRELATED,
    R: int = 100,
    name: str | None = None,
    compute_optimum: bool = True,
) -> KnapsackInstance:
    """Pisinger-style random knapsack instance. Capacity is half the total weight."""
    if n < 1:
        raise ValueError("n must be >= 1")
    R = int(R)
    weights = rng.integers(1, R + 1, size=n, dtype=np.int64)
    if correlation is Correlation.UNCORRELATED:
        values = rng.integers(1, R + 1, size=n, dtype=np.int64)
    elif correlation is Correlation.WEAKLY:
        delta = max(1, R // 10)
        noise = rng.integers(-delta, delta + 1, size=n, dtype=np.int64)
        values = np.maximum(1, weights + noise)
    elif correlation is Correlation.STRONGLY:
        values = weights + max(1, R // 10)
    else:
        raise ValueError(correlation)
    capacity = int(max(1, weights.sum() // 2))
    # Guarantee at least one item fits.
    capacity = int(max(capacity, int(weights.min())))
    opt = exact_optimum(values, weights, capacity) if compute_optimum else None
    label = name or f"knapsack_{correlation.value}_n{n}"
    return KnapsackInstance(
        values=values,
        weights=weights,
        capacity=capacity,
        correlation=correlation,
        optimum=opt,
        name=label,
    )


def repair_greedy(bits: np.ndarray, values: np.ndarray, weights: np.ndarray, capacity: int) -> np.ndarray:
    """Drop selected items with lowest value/weight until the pack is feasible.

    Ties break toward heavier items (they are dropped first). Items that alone
    exceed capacity are always dropped.
    """
    x = np.asarray(bits, dtype=np.int64).copy()
    x = np.clip(x, 0, 1)
    too_heavy = weights > capacity
    x[too_heavy] = 0
    total_w = int(x @ weights)
    if total_w <= capacity:
        return x

    selected = np.flatnonzero(x)
    # Efficiency; inf-safe because selected items have weight >= 1 after too_heavy filter.
    ratio = values[selected].astype(float) / weights[selected].astype(float)
    # Drop worst ratio first; if equal, drop heavier.
    order = np.lexsort((-weights[selected], ratio))
    for idx in selected[order]:
        x[idx] = 0
        total_w -= int(weights[idx])
        if total_w <= capacity:
            break
    return x


class KnapsackProblem(Problem):
    def __init__(self, instance: KnapsackInstance) -> None:
        self.instance = instance
        self.values = np.asarray(instance.values, dtype=np.int64)
        self.weights = np.asarray(instance.weights, dtype=np.int64)
        self.capacity = int(instance.capacity)
        self.name = instance.name
        self.encoding = Encoding.BINARY
        self.dimension = int(self.values.size)
        self.maximize = True
        self.known_optimum = None if instance.optimum is None else float(instance.optimum)

    @classmethod
    def from_generator(
        cls,
        n: int,
        rng: np.random.Generator,
        *,
        correlation: Correlation = Correlation.UNCORRELATED,
        R: int = 100,
    ) -> KnapsackProblem:
        return cls(generate_instance(n, rng, correlation=correlation, R=R))

    @classmethod
    def from_file(cls, path: str | Path) -> KnapsackProblem:
        return cls(KnapsackInstance.load(path))

    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        bits = rng.integers(0, 2, size=self.dimension, dtype=np.int64)
        return self.repair(bits)

    def evaluate(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.int64)
        if int(x @ self.weights) > self.capacity:
            raise ValueError("infeasible knapsack chromosome passed to evaluate; call repair first")
        return float(x @ self.values)

    def crossover(
        self,
        parent_a: np.ndarray,
        parent_b: np.ndarray,
        rng: np.random.Generator,
        p_c: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        c1, c2 = one_point_crossover(parent_a, parent_b, rng, p_c=p_c)
        return self.repair(c1), self.repair(c2)

    def mutate(
        self,
        chromosome: np.ndarray,
        rng: np.random.Generator,
        p_m: float,
    ) -> np.ndarray:
        return self.repair(bit_flip_mutate(chromosome, rng, p_m=p_m))

    def repair(self, chromosome: np.ndarray) -> np.ndarray:
        return repair_greedy(chromosome, self.values, self.weights, self.capacity)

    def is_feasible(self, x: np.ndarray) -> bool:
        x = np.asarray(x, dtype=np.int64)
        return bool(np.all((x == 0) | (x == 1)) and int(x @ self.weights) <= self.capacity)


def write_sample_instances(directory: str | Path, seed: int = 0) -> list[Path]:
    """Write a few small Pisinger-style instances (Phase 0 data/)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    written: list[Path] = []
    specs = [
        (20, Correlation.UNCORRELATED, "uncorrelated_n20.json"),
        (20, Correlation.WEAKLY, "weakly_n20.json"),
        (20, Correlation.STRONGLY, "strongly_n20.json"),
    ]
    for n, corr, filename in specs:
        inst = generate_instance(n, rng, correlation=corr, name=Path(filename).stem)
        path = directory / filename
        inst.save(path)
        written.append(path)
    return written


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    paths = write_sample_instances(root / "data" / "knapsack")
    for p in paths:
        print(p)
