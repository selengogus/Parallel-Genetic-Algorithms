"""Parallel engines: Model A (master–worker) and Model B (islands)."""

from pga.parallel.island_mp import IslandConfig, IslandGAResult, run_island_multiprocessing, run_islands_serial
from pga.parallel.master_worker import ProcessPoolEvaluator, run_master_worker

__all__ = [
    "IslandConfig",
    "IslandGAResult",
    "ProcessPoolEvaluator",
    "run_island_multiprocessing",
    "run_islands_serial",
    "run_master_worker",
]
