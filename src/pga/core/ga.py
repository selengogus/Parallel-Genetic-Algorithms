"""Sequential GA engine (README §2.2).

Symbols match the spec tuple
``GA = (Enc, P₀, N, fit, Sel, Cx, Mut, Rep, p_c, p_m, Stop)``:

* ``N``  – ``GAConfig.population_size``
* ``p_c`` – ``crossover_prob``
* ``p_m`` – ``mutation_prob`` (per-gene for real/binary, per-individual for TSP inversion)
* ``k``  – ``tournament_size``
* ``e``  – ``elitism`` (best ``e`` of the previous generation copied unchanged)
* ``G``  – ``generations`` (stopping criterion for Phase 1)
* ``Sel`` – tournament selection
* ``Rep`` – generational replacement + elitism

Loop::

    P ← initialize(N)
    evaluate(P)
    for g = 1 … G:
        parents   ← Sel(P)
        offspring ← Mut(Cx(parents, p_c), p_m)
        evaluate(offspring)
        P ← Rep(P, offspring, elitism e)
    return best(P)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pga.core.operators import tournament_indices
from pga.core.population import Population
from pga.problems.base import Problem
from pga.utils.logging import GenerationRecord
from pga.utils.seeding import make_rng
from pga.utils.timing import Timer


@dataclass
class GAConfig:
    """Tunable sequential-GA parameters (README §2.2). Names kept for later YAML."""

    population_size: int = 50  # N
    generations: int = 100  # G
    crossover_prob: float = 0.9  # p_c
    mutation_prob: float = 0.1  # p_m
    tournament_size: int = 3  # k
    elitism: int = 1  # e
    seed: int = 0

    def validate(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size N must be >= 2")
        if self.generations < 0:
            raise ValueError("generations G must be >= 0")
        if not 0.0 <= self.crossover_prob <= 1.0:
            raise ValueError("crossover_prob p_c must be in [0, 1]")
        if not 0.0 <= self.mutation_prob <= 1.0:
            raise ValueError("mutation_prob p_m must be in [0, 1]")
        if self.tournament_size < 1:
            raise ValueError("tournament_size k must be >= 1")
        if self.elitism < 0 or self.elitism >= self.population_size:
            raise ValueError("elitism e must satisfy 0 <= e < N")


@dataclass
class GAResult:
    best_chromosome: np.ndarray
    best_objective: float
    best_fitness: float
    history: list[GenerationRecord]
    n_evaluations: int
    wall_seconds: float
    config: GAConfig
    problem_name: str
    seed: int
    population: Population = field(repr=False)

    @property
    def best_per_generation(self) -> list[float]:
        return [row.best_objective for row in self.history]


def _record(generation: int, pop: Population, n_evaluations: int) -> GenerationRecord:
    return GenerationRecord(
        generation=generation,
        best_fitness=float(pop.fitnesses.max()),
        mean_fitness=float(pop.fitnesses.mean()),
        best_objective=float(pop.objectives[pop.best_index]),
        mean_objective=float(pop.objectives.mean()),
        n_evaluations=n_evaluations,
    )


def initialize_population(problem: Problem, config: GAConfig, rng: np.random.Generator) -> Population:
    chromosomes = [problem.repair(problem.random_solution(rng)) for _ in range(config.population_size)]
    objectives = problem.evaluate_many(chromosomes)
    fitnesses = problem.fitness_many(objectives)
    return Population(chromosomes, objectives, fitnesses)


def _breed_offspring(
    problem: Problem,
    pop: Population,
    config: GAConfig,
    rng: np.random.Generator,
    n_off: int,
) -> list[np.ndarray]:
    """Tournament → crossover → mutation → repair, producing ``n_off`` children."""
    n_parents = n_off if n_off % 2 == 0 else n_off + 1
    parent_idx = tournament_indices(pop.fitnesses, config.tournament_size, rng, n_parents)
    offspring: list[np.ndarray] = []
    for i in range(0, n_parents, 2):
        a = pop.chromosomes[int(parent_idx[i])]
        b = pop.chromosomes[int(parent_idx[i + 1])]
        c1, c2 = problem.crossover(a, b, rng, config.crossover_prob)
        c1 = problem.repair(problem.mutate(c1, rng, config.mutation_prob))
        c2 = problem.repair(problem.mutate(c2, rng, config.mutation_prob))
        offspring.append(c1)
        offspring.append(c2)
    return offspring[:n_off]


def run_sequential(problem: Problem, config: GAConfig | None = None) -> GAResult:
    """Run the sequential generational GA. Same seed ⇒ same result on one machine.

    Elites are copied with their cached objective; only the ``N-e`` offspring
    are evaluated each generation (the step later parallelised in Model A).
    """
    cfg = config or GAConfig()
    cfg.validate()
    rng = make_rng(cfg.seed)
    timer = Timer().start()

    pop = initialize_population(problem, cfg, rng)
    n_eval = cfg.population_size
    history = [_record(0, pop, n_eval)]
    n = cfg.population_size
    e = cfg.elitism
    n_off = n - e

    for g in range(1, cfg.generations + 1):
        if e:
            elite_idx = np.argpartition(pop.fitnesses, -e)[-e:]
            elite_chrom = [pop.chromosomes[int(i)].copy() for i in elite_idx]
            elite_obj = pop.objectives[elite_idx].copy()
            elite_fit = pop.fitnesses[elite_idx].copy()
        else:
            elite_chrom, elite_obj, elite_fit = [], np.empty(0), np.empty(0)

        offspring = _breed_offspring(problem, pop, cfg, rng, n_off)
        off_obj = problem.evaluate_many(offspring)
        off_fit = problem.fitness_many(off_obj)
        n_eval += n_off

        chromosomes = elite_chrom + offspring
        objectives = np.concatenate([elite_obj, off_obj]) if e else off_obj
        fitnesses = np.concatenate([elite_fit, off_fit]) if e else off_fit
        pop = Population(chromosomes, objectives, fitnesses)
        history.append(_record(g, pop, n_eval))

    return GAResult(
        best_chromosome=pop.best_chromosome().copy(),
        best_objective=pop.best_objective(),
        best_fitness=pop.best_fitness(),
        history=history,
        n_evaluations=n_eval,
        wall_seconds=timer.elapsed,
        config=cfg,
        problem_name=problem.name,
        seed=cfg.seed,
        population=pop,
    )
