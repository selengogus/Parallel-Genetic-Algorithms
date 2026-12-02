"""Population of chromosomes plus cached objective / fitness vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Population:
    chromosomes: list[np.ndarray]
    objectives: np.ndarray
    fitnesses: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.chromosomes)
        self.objectives = np.asarray(self.objectives, dtype=float)
        self.fitnesses = np.asarray(self.fitnesses, dtype=float)
        if self.objectives.shape != (n,) or self.fitnesses.shape != (n,):
            raise ValueError("objectives/fitnesses length must match population size")

    def __len__(self) -> int:
        return len(self.chromosomes)

    @property
    def best_index(self) -> int:
        return int(np.argmax(self.fitnesses))

    def best_chromosome(self) -> np.ndarray:
        return self.chromosomes[self.best_index]

    def best_objective(self) -> float:
        return float(self.objectives[self.best_index])

    def best_fitness(self) -> float:
        return float(self.fitnesses[self.best_index])

    def copy(self) -> Population:
        return Population(
            chromosomes=[c.copy() for c in self.chromosomes],
            objectives=self.objectives.copy(),
            fitnesses=self.fitnesses.copy(),
        )
