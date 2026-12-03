"""Parallel engines.

Phase 2: Model A (master–worker) with a local process pool or FastAPI workers.
Phase 3: Model B (island model) – still stubs.
"""

from pga.parallel.master_worker import ProcessPoolEvaluator, run_master_worker

__all__ = ["ProcessPoolEvaluator", "run_master_worker"]
