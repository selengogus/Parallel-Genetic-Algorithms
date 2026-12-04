#!/usr/bin/env python3
"""Run one GA from a YAML config and optionally append a CSV row (Phase 4).

YAML ``model``:
  sequential     – baseline
  master_worker  – Model A; ``parallel.backend`` = ``process`` or ``http``
  island         – Model B; see ``island:`` (n_islands, migration_interval, ...)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from pga.core.ga import GAConfig, GAResult, run_sequential  # noqa: E402
from pga.parallel.island_mp import IslandConfig, parse_migration_interval, run_island_multiprocessing  # noqa: E402
from pga.parallel.master_worker import ProcessPoolEvaluator, run_master_worker  # noqa: E402
from pga.problems.base import Problem  # noqa: E402
from pga.problems.registry import build_problem  # noqa: E402
from pga.utils.results import append_csv, row_from_result  # noqa: E402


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


def island_from_dict(data: dict, ga_cfg: GAConfig) -> IslandConfig:
    interval = parse_migration_interval(data.get("migration_interval", 10))
    cfg = IslandConfig(
        n_islands=int(data.get("n_islands", data.get("p", 4))),
        migration_interval=interval,
        migration_rate=int(data.get("migration_rate", 2)),
        topology=str(data.get("topology", "ring")),
        policy=str(data.get("policy", "best_replace_worst")),
    )
    cfg.validate(ga_cfg.population_size)
    return cfg


def run_from_config(cfg: dict, *, workers: int | None = None) -> tuple[Problem, GAResult, dict]:
    """Build the problem and run the model described by ``cfg``. Returns (problem, result, extra)."""
    model = cfg.get("model", "sequential")
    problem = build_problem(cfg["problem"], cfg.get("problem_params"))
    ga_cfg = ga_from_dict(cfg.get("ga", {}))
    par = dict(cfg.get("parallel", {}) or {})

    if model == "sequential":
        return problem, run_sequential(problem, ga_cfg), {}

    if model == "master_worker":
        backend = par.get("backend", "process")
        if backend == "process":
            n = int(workers or par.get("workers", 2))
            chunks = int(par.get("chunks_per_worker", 1))
            with ProcessPoolEvaluator(problem, n, chunks_per_worker=chunks) as ev:
                result = run_master_worker(problem, ga_cfg, evaluator=ev)
            return problem, result, {"backend": "process", "workers": n, "chunks_per_worker": chunks}
        if backend == "http":
            from pga.parallel.http_client import HttpEvaluator

            urls = list(par.get("worker_urls") or [])
            if workers:
                urls = urls[:workers]
            with HttpEvaluator(cfg["problem"], cfg.get("problem_params"), urls) as ev:
                result = run_master_worker(problem, ga_cfg, evaluator=ev)
            return problem, result, {"backend": "http", "workers": len(urls), "worker_urls": urls}
        raise SystemExit(f"unknown parallel.backend {backend!r} (process | http)")

    if model == "island":
        island_raw = dict(cfg.get("island") or par)
        icfg = island_from_dict(island_raw, ga_cfg)
        bundled = run_island_multiprocessing(problem, ga_cfg, icfg)
        extra = {
            "n_islands": icfg.n_islands,
            "topology": icfg.topology,
            "migration_interval": icfg.migration_interval,
            "migration_rate": icfg.migration_rate,
            "backend": "island_mp",
        }
        return problem, bundled.result, extra

    raise SystemExit(f"model={model!r} not implemented (sequential, master_worker, island)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a GA from a YAML config.")
    parser.add_argument("--config", required=True, type=Path, help="YAML experiment config")
    parser.add_argument("--workers", type=int, default=None, help="override parallel.workers")
    parser.add_argument("--seed", type=int, default=None, help="override ga.seed")
    parser.add_argument("--output", type=Path, default=None, help="append one CSV row (Phase 4)")
    parser.add_argument("--show-chromosome", action="store_true", help="print the best chromosome")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.setdefault("ga", {})["seed"] = args.seed
    problem, result, par_info = run_from_config(cfg, workers=args.workers)
    model = cfg.get("model", "sequential")
    if args.output is not None:
        append_csv(
            args.output,
            row_from_result(
                result,
                problem,
                config_path=str(args.config),
                model=model,
                extra=par_info,
            ),
        )
    payload = {
        "problem": result.problem_name,
        "model": model,
        **({"parallel": par_info} if par_info else {}),
        "seed": result.seed,
        "best_objective": result.best_objective,
        "known_optimum": getattr(problem, "known_optimum", None),
        "n_evaluations": result.n_evaluations,
        "generations": len(result.history) - 1,
        "wall_seconds": result.wall_seconds,
        "timings": {k: round(v, 6) if isinstance(v, float) else v for k, v in result.timings.items()},
        **({"csv": str(args.output)} if args.output else {}),
    }
    if args.show_chromosome:
        payload["best_chromosome"] = result.best_chromosome.tolist()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
