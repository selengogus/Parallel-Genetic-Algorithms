"""Model B — island model, MPI (README Phase 3, optional).

Not implemented. Multi-machine work for this course uses FastAPI master–worker
(Phase 2). Shared-memory islands are ``island_mp.py``. Do not block on OpenMPI.
"""


def run_island_mpi(*_args, **_kwargs):  # pragma: no cover
    raise NotImplementedError(
        "MPI islands are optional. Use pga.parallel.island_mp.run_island_multiprocessing."
    )
