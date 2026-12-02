"""Per-generation records written by the sequential engine (and later parallel ones)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GenerationRecord:
    generation: int
    best_fitness: float
    mean_fitness: float
    best_objective: float
    mean_objective: float
    n_evaluations: int
