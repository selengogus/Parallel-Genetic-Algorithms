"""Selection, crossover and mutation, grouped by encoding (README §3).

Real (Rastrigin): SBX or BLX-α crossover, Gaussian mutation, clamp to bounds.
Permutation (TSP): Order Crossover (OX) or PMX; inversion / swap mutation.
Binary (Knapsack): one-point or uniform crossover, bit-flip mutation.

Selection is encoding-agnostic: tournament of size ``k``.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def tournament_indices(
    fitnesses: np.ndarray,
    k: int,
    rng: np.random.Generator,
    n_winners: int,
) -> np.ndarray:
    """Return ``n_winners`` indices chosen by tournament selection (max fitness).

    Each tournament draws ``k`` distinct individuals (without replacement).
    """
    n = int(fitnesses.shape[0])
    if n == 0:
        raise ValueError("empty population")
    k = max(1, min(int(k), n))
    winners = np.empty(n_winners, dtype=np.int64)
    for i in range(n_winners):
        contestants = rng.choice(n, size=k, replace=False)
        winners[i] = contestants[int(np.argmax(fitnesses[contestants]))]
    return winners


# ---------------------------------------------------------------------------
# Real encoding
# ---------------------------------------------------------------------------


def _as_bounds(low: float | np.ndarray, high: float | np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    lo = np.broadcast_to(np.asarray(low, dtype=float), (n,)).copy()
    hi = np.broadcast_to(np.asarray(high, dtype=float), (n,)).copy()
    return lo, hi


def clamp(x: np.ndarray, low: float | np.ndarray, high: float | np.ndarray) -> np.ndarray:
    lo, hi = _as_bounds(low, high, x.size)
    return np.clip(np.asarray(x, dtype=float), lo, hi)


def sbx(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
    *,
    p_c: float,
    eta: float = 15.0,
    low: float | np.ndarray = -5.12,
    high: float | np.ndarray = 5.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulated Binary Crossover (Deb & Agrawal), with bound-aware ``beta_q``."""
    p1 = np.asarray(parent_a, dtype=float).copy()
    p2 = np.asarray(parent_b, dtype=float).copy()
    if p1.shape != p2.shape:
        raise ValueError("parents must have the same shape")
    if rng.random() >= p_c:
        return p1, p2

    n = p1.size
    lo, hi = _as_bounds(low, high, n)
    c1 = p1.copy()
    c2 = p2.copy()
    eps = 1e-14

    for i in range(n):
        if rng.random() > 0.5:
            continue
        x1, x2 = float(p1[i]), float(p2[i])
        if abs(x1 - x2) < eps:
            continue
        y1, y2 = (x1, x2) if x1 < x2 else (x2, x1)
        lb, ub = float(lo[i]), float(hi[i])

        rand = float(rng.random())
        beta = 1.0 + (2.0 * (y1 - lb) / (y2 - y1))
        alpha = 2.0 - beta ** -(eta + 1.0)
        if rand <= 1.0 / alpha:
            betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
        else:
            betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))
        child1 = 0.5 * ((y1 + y2) - betaq * (y2 - y1))

        beta = 1.0 + (2.0 * (ub - y2) / (y2 - y1))
        alpha = 2.0 - beta ** -(eta + 1.0)
        if rand <= 1.0 / alpha:
            betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
        else:
            betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))
        child2 = 0.5 * ((y1 + y2) + betaq * (y2 - y1))

        child1 = min(max(child1, lb), ub)
        child2 = min(max(child2, lb), ub)
        if rng.random() < 0.5:
            c1[i], c2[i] = child2, child1
        else:
            c1[i], c2[i] = child1, child2
    return c1, c2


def blx_alpha(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
    *,
    p_c: float,
    alpha: float = 0.5,
    low: float | np.ndarray = -5.12,
    high: float | np.ndarray = 5.12,
) -> tuple[np.ndarray, np.ndarray]:
    """BLX-α crossover. Each gene is sampled from an interval expanded by ``alpha``."""
    p1 = np.asarray(parent_a, dtype=float).copy()
    p2 = np.asarray(parent_b, dtype=float).copy()
    if rng.random() >= p_c:
        return p1, p2
    lo, hi = _as_bounds(low, high, p1.size)
    y1 = np.minimum(p1, p2)
    y2 = np.maximum(p1, p2)
    spread = y2 - y1
    lower = y1 - alpha * spread
    upper = y2 + alpha * spread
    c1 = rng.uniform(lower, upper)
    c2 = rng.uniform(lower, upper)
    return clamp(c1, lo, hi), clamp(c2, lo, hi)


def gaussian_mutate(
    chromosome: np.ndarray,
    rng: np.random.Generator,
    *,
    p_m: float,
    sigma: float | np.ndarray,
    low: float | np.ndarray,
    high: float | np.ndarray,
) -> np.ndarray:
    """Per-gene Gaussian mutation with probability ``p_m``, then clamp."""
    y = np.asarray(chromosome, dtype=float).copy()
    mask = rng.random(y.size) < p_m
    if not np.any(mask):
        return clamp(y, low, high)
    noise = rng.normal(0.0, 1.0, size=int(mask.sum()))
    y[mask] += np.asarray(sigma, dtype=float) * noise
    return clamp(y, low, high)


# ---------------------------------------------------------------------------
# Permutation encoding
# ---------------------------------------------------------------------------


def is_permutation(x: np.ndarray) -> bool:
    """True iff ``x`` is a permutation of ``0..n-1``."""
    n = x.size
    if x.dtype.kind not in "iu":
        return False
    return bool(np.array_equal(np.sort(x), np.arange(n)))


def _crossover_cut(n: int, rng: np.random.Generator) -> tuple[int, int]:
    if n < 2:
        return 0, 0
    a, b = int(rng.integers(0, n)), int(rng.integers(0, n))
    if a == b:
        b = (a + 1) % n
    return (a, b) if a < b else (b, a)


def order_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
    *,
    p_c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Davis Order Crossover (OX). Segment from one parent, fill from the other."""
    p1 = np.asarray(parent_a).copy()
    p2 = np.asarray(parent_b).copy()
    if rng.random() >= p_c:
        return p1, p2
    return _ox_one(p1, p2, rng), _ox_one(p2, p1, rng)


def _ox_one(keep: np.ndarray, fill_from: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = keep.size
    a, b = _crossover_cut(n, rng)
    child = np.full(n, -1, dtype=keep.dtype)
    child[a : b + 1] = keep[a : b + 1]
    taken = set(int(v) for v in child[a : b + 1])
    fill = [int(v) for v in fill_from if int(v) not in taken]
    pos = [i for i in range(n) if i < a or i > b]
    for i, gene in zip(pos, fill, strict=True):
        child[i] = gene
    return child


def pmx(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
    *,
    p_c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Partially Mapped Crossover (PMX)."""
    p1 = np.asarray(parent_a).copy()
    p2 = np.asarray(parent_b).copy()
    if rng.random() >= p_c:
        return p1, p2
    return _pmx_one(p1, p2, rng), _pmx_one(p2, p1, rng)


def _pmx_one(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = p1.size
    a, b = _crossover_cut(n, rng)
    child = np.empty(n, dtype=p1.dtype)
    child[a : b + 1] = p1[a : b + 1]
    # Positions of genes copied from p1. If p2 offers one of those genes,
    # follow p1[i] → p2[i] until the gene is free (standard PMX lookup).
    swath = {int(p1[i]): i for i in range(a, b + 1)}

    def resolve(gene: int) -> int:
        seen: set[int] = set()
        while gene in swath and gene not in seen:
            seen.add(gene)
            gene = int(p2[swath[gene]])
        return gene

    for i in range(n):
        if a <= i <= b:
            continue
        child[i] = resolve(int(p2[i]))
    return child


def inversion_mutate(
    chromosome: np.ndarray,
    rng: np.random.Generator,
    *,
    p_m: float,
) -> np.ndarray:
    """With probability ``p_m``, reverse a random slice (2-opt style)."""
    y = np.asarray(chromosome).copy()
    if y.size < 2 or rng.random() >= p_m:
        return y
    a, b = _crossover_cut(y.size, rng)
    y[a : b + 1] = y[a : b + 1][::-1]
    return y


def swap_mutate(
    chromosome: np.ndarray,
    rng: np.random.Generator,
    *,
    p_m: float,
) -> np.ndarray:
    """With probability ``p_m``, swap two random positions."""
    y = np.asarray(chromosome).copy()
    if y.size < 2 or rng.random() >= p_m:
        return y
    i, j = rng.choice(y.size, size=2, replace=False)
    y[i], y[j] = y[j], y[i]
    return y


# ---------------------------------------------------------------------------
# Binary encoding
# ---------------------------------------------------------------------------


def one_point_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
    *,
    p_c: float,
) -> tuple[np.ndarray, np.ndarray]:
    p1 = np.asarray(parent_a).copy()
    p2 = np.asarray(parent_b).copy()
    n = p1.size
    if n < 2 or rng.random() >= p_c:
        return p1, p2
    cut = int(rng.integers(1, n))
    c1 = np.concatenate([p1[:cut], p2[cut:]])
    c2 = np.concatenate([p2[:cut], p1[cut:]])
    return c1, c2


def uniform_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
    *,
    p_c: float,
) -> tuple[np.ndarray, np.ndarray]:
    p1 = np.asarray(parent_a).copy()
    p2 = np.asarray(parent_b).copy()
    if rng.random() >= p_c:
        return p1, p2
    mask = rng.random(p1.size) < 0.5
    c1 = np.where(mask, p1, p2)
    c2 = np.where(mask, p2, p1)
    return c1, c2


def bit_flip_mutate(
    chromosome: np.ndarray,
    rng: np.random.Generator,
    *,
    p_m: float,
) -> np.ndarray:
    """Flip each bit independently with probability ``p_m``."""
    y = np.asarray(chromosome).copy()
    mask = rng.random(y.size) < p_m
    y[mask] = 1 - y[mask]
    return y.astype(y.dtype, copy=False)
