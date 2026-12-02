"""Model A — master–worker (README Phase 2).

One population. Selection / crossover / mutation stay on the coordinator.
Fitness evaluation is split across workers. Course requirement: FastAPI so
workers can be other processes or machines. Not implemented in Phase 1.
"""


def evaluate_fitness_parallel(*_args, **_kwargs):  # pragma: no cover
    raise NotImplementedError("Phase 2: master–worker fitness via FastAPI / process pool")
