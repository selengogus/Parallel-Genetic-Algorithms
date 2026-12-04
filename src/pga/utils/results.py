"""One CSV row per GA run (README Phase 4)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

from pga.core.ga import GAResult
from pga.problems.base import Problem

FIELDNAMES = [
    "timestamp",
    "config",
    "model",
    "problem",
    "seed",
    "population_size",
    "generations",
    "best_objective",
    "best_fitness",
    "known_optimum",
    "gap",
    "n_evaluations",
    "wall_seconds",
    "backend",
    "workers",
    "n_islands",
    "topology",
    "migration_interval",
    "migration_rate",
]


def _gap(best: float, optimum: float | None, maximize: bool) -> float | None:
    if optimum is None:
        return None
    if maximize:
        if optimum == 0:
            return None
        return (optimum - best) / abs(optimum) * 100.0
    denom = abs(optimum) if optimum != 0 else 1.0
    return (best - optimum) / denom * 100.0


def row_from_result(
    result: GAResult,
    problem: Problem,
    *,
    config_path: str = "",
    model: str = "sequential",
    extra: dict | None = None,
) -> dict:
    extra = extra or {}
    timings = result.timings or {}
    opt = getattr(problem, "known_optimum", None)
    maximize = bool(getattr(problem, "maximize", False))
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": config_path,
        "model": model,
        "problem": result.problem_name,
        "seed": result.seed,
        "population_size": result.config.population_size,
        "generations": result.config.generations,
        "best_objective": result.best_objective,
        "best_fitness": result.best_fitness,
        "known_optimum": opt,
        "gap": _gap(result.best_objective, opt, maximize),
        "n_evaluations": result.n_evaluations,
        "wall_seconds": result.wall_seconds,
        "backend": extra.get("backend") or timings.get("model") or "",
        "workers": extra.get("workers", ""),
        "n_islands": extra.get("n_islands") or timings.get("n_islands", ""),
        "topology": extra.get("topology") or timings.get("topology", ""),
        "migration_interval": extra.get("migration_interval", timings.get("migration_interval", "")),
        "migration_rate": extra.get("migration_rate", timings.get("migration_rate", "")),
    }


def append_csv(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDNAMES})
