"""Operator invariants: permutations stay permutations, bounds/bits stay valid."""

from __future__ import annotations

import numpy as np
import pytest

from pga.core.operators import (
    bit_flip_mutate,
    blx_alpha,
    gaussian_mutate,
    inversion_mutate,
    is_permutation,
    one_point_crossover,
    order_crossover,
    pmx,
    sbx,
    swap_mutate,
    tournament_indices,
    uniform_crossover,
)

N_TRIALS = 80
RNG = np.random.default_rng(0)


def random_perm(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(n)


def test_tournament_picks_best_of_k_when_k_equals_n():
    fit = np.array([0.1, 5.0, 0.2, 0.0])
    rng = np.random.default_rng(3)
    winners = tournament_indices(fit, k=4, rng=rng, n_winners=20)
    assert np.all(winners == 1)


def test_sbx_and_gaussian_stay_in_bounds():
    low, high = -5.12, 5.12
    for _ in range(N_TRIALS):
        p1 = RNG.uniform(low, high, size=8)
        p2 = RNG.uniform(low, high, size=8)
        c1, c2 = sbx(p1, p2, RNG, p_c=1.0, eta=15.0, low=low, high=high)
        assert np.all(c1 >= low - 1e-12) and np.all(c1 <= high + 1e-12)
        assert np.all(c2 >= low - 1e-12) and np.all(c2 <= high + 1e-12)
        m = gaussian_mutate(c1, RNG, p_m=0.5, sigma=0.5, low=low, high=high)
        assert np.all(m >= low - 1e-12) and np.all(m <= high + 1e-12)


def test_blx_alpha_stays_in_bounds():
    low, high = -5.12, 5.12
    p1 = RNG.uniform(low, high, size=6)
    p2 = RNG.uniform(low, high, size=6)
    c1, c2 = blx_alpha(p1, p2, RNG, p_c=1.0, alpha=0.5, low=low, high=high)
    assert np.all((c1 >= low) & (c1 <= high))
    assert np.all((c2 >= low) & (c2 <= high))


@pytest.mark.parametrize("op", [order_crossover, pmx])
def test_permutation_crossover_preserves_permutations(op):
    n = 12
    for _ in range(N_TRIALS):
        p1, p2 = random_perm(n, RNG), random_perm(n, RNG)
        c1, c2 = op(p1, p2, RNG, p_c=1.0)
        assert is_permutation(c1), c1
        assert is_permutation(c2), c2


@pytest.mark.parametrize("op", [inversion_mutate, swap_mutate])
def test_permutation_mutation_preserves_permutations(op):
    n = 15
    for _ in range(N_TRIALS):
        parent = random_perm(n, RNG)
        child = op(parent, RNG, p_m=1.0)
        assert is_permutation(child), child
        assert child is not parent


def test_ox_without_crossover_returns_copies():
    p1, p2 = random_perm(8, RNG), random_perm(8, RNG)
    rng = np.random.default_rng(1)
    c1, c2 = order_crossover(p1, p2, rng, p_c=0.0)
    assert np.array_equal(c1, p1) and np.array_equal(c2, p2)


def test_binary_crossover_and_bitflip_stay_01():
    for _ in range(N_TRIALS):
        p1 = RNG.integers(0, 2, size=20)
        p2 = RNG.integers(0, 2, size=20)
        for cx in (one_point_crossover, uniform_crossover):
            c1, c2 = cx(p1, p2, RNG, p_c=1.0)
            assert set(np.unique(c1)).issubset({0, 1})
            assert set(np.unique(c2)).issubset({0, 1})
            assert c1.size == 20
        flipped = bit_flip_mutate(p1, RNG, p_m=0.3)
        assert set(np.unique(flipped)).issubset({0, 1})
