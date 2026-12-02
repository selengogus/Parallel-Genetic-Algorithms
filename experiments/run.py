#!/usr/bin/env python3
"""Run one sequential GA from a YAML config. Phase 4 will extend this to CSV batches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from pga.core.ga import GAConfig, run_sequential  # noqa: E402
from pga.problems.registry import build_problem  # noqa: E402


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def ga_from_dict(data: dict) -> GAConfig:
    keys = {
        "population_size",
        "generations",
        "crossover_prob",
        "mutation_prob",
        "tournament_size",
        "elitism",
        "seed",
    }
    return GAConfig(**{k: data[k] for k in keys if k in data})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a sequential GA from YAML.")
    parser.add_argument("--config", required=True, type=Path, help="YAML experiment config")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    model = cfg.get("model", "sequential")
    if model != "sequential":
        raise SystemExit(f"model={model!r} is not implemented in Phase 1 (sequential only)")

    problem = build_problem(cfg["problem"], cfg.get("problem_params"))
    result = run_sequential(problem, ga_from_dict(cfg.get("ga", {})))
    payload = {
        "problem": result.problem_name,
        "model": model,
        "seed": result.seed,
        "best_objective": result.best_objective,
        "best_fitness": result.best_fitness,
        "n_evaluations": result.n_evaluations,
        "wall_seconds": result.wall_seconds,
        "generations": len(result.history) - 1,
        "known_optimum": getattr(problem, "known_optimum", None),
        "best_chromosome": result.best_chromosome.tolist(),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
