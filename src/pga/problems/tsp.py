"""Travelling Salesman Problem (permutation encoding). README §3 Problem 2.

Chromosomes are permutations of city indices ``0..n-1``. Distance is the TSPLIB
``EUC_2D`` rounding (nearest integer of Euclidean distance) when coordinates
come from a ``.tsp`` file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pga.core.operators import inversion_mutate, order_crossover
from pga.problems.base import Encoding, Problem

# berlin52 optimum published in TSPLIB.
BERLIN52_OPTIMUM = 7542


def nint(value: float) -> int:
    """TSPLIB nearest-integer: floor(x + 0.5)."""
    return int(np.floor(value + 0.5))


def euclidean_nint_matrix(coords: np.ndarray) -> np.ndarray:
    """Pairwise EUC_2D distances as used by TSPLIB."""
    n = coords.shape[0]
    dist = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            xd = float(coords[i, 0] - coords[j, 0])
            yd = float(coords[i, 1] - coords[j, 1])
            d = nint(float(np.sqrt(xd * xd + yd * yd)))
            dist[i, j] = dist[j, i] = d
    return dist


def parse_tsplib(path: str | Path) -> tuple[str, np.ndarray]:
    """Parse a TSPLIB95 ``NODE_COORD_SECTION`` (EUC_2D) file."""
    name = Path(path).stem
    coords: list[tuple[float, float]] = []
    in_section = False
    with Path(path).open(encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            upper = line.upper()
            if upper.startswith("NAME"):
                _, _, rest = line.partition(":")
                name = rest.strip() or name
            if upper.startswith("NODE_COORD_SECTION"):
                in_section = True
                continue
            if upper.startswith("EOF") or upper.startswith("EDGE_WEIGHT"):
                in_section = False
                continue
            if not in_section:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            coords.append((float(parts[1]), float(parts[2])))
    if not coords:
        raise ValueError(f"no coordinates in {path}")
    return name, np.asarray(coords, dtype=float)


class TSPProblem(Problem):
    def __init__(
        self,
        dist: np.ndarray,
        *,
        name: str = "tsp",
        coords: np.ndarray | None = None,
        known_optimum: float | None = None,
    ) -> None:
        dist = np.asarray(dist)
        if dist.ndim != 2 or dist.shape[0] != dist.shape[1]:
            raise ValueError("dist must be a square matrix")
        self.dist = dist
        self.coords = None if coords is None else np.asarray(coords, dtype=float)
        self.name = name
        self.encoding = Encoding.PERMUTATION
        self.dimension = int(dist.shape[0])
        self.maximize = False
        self.known_optimum = known_optimum

    @classmethod
    def from_tsplib(cls, path: str | Path, *, known_optimum: float | None = None) -> TSPProblem:
        name, coords = parse_tsplib(path)
        dist = euclidean_nint_matrix(coords)
        opt = known_optimum
        if opt is None and name.lower().startswith("berlin52"):
            opt = float(BERLIN52_OPTIMUM)
        return cls(dist, name=name, coords=coords, known_optimum=opt)

    @classmethod
    def random_euclidean(
        cls,
        n: int,
        rng: np.random.Generator,
        *,
        box: float = 100.0,
        name: str | None = None,
    ) -> TSPProblem:
        """Synthetic Euclidean instance for tests (not TSPLIB)."""
        coords = rng.uniform(0.0, box, size=(n, 2))
        dist = euclidean_nint_matrix(coords)
        return cls(dist, name=name or f"euclid_{n}", coords=coords)

    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.permutation(self.dimension)

    def evaluate(self, x: np.ndarray) -> float:
        tour = np.asarray(x)
        n = tour.size
        total = 0
        for i in range(n):
            total += int(self.dist[int(tour[i]), int(tour[(i + 1) % n])])
        return float(total)

    def crossover(
        self,
        parent_a: np.ndarray,
        parent_b: np.ndarray,
        rng: np.random.Generator,
        p_c: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        return order_crossover(parent_a, parent_b, rng, p_c=p_c)

    def mutate(
        self,
        chromosome: np.ndarray,
        rng: np.random.Generator,
        p_m: float,
    ) -> np.ndarray:
        return inversion_mutate(chromosome, rng, p_m=p_m)
