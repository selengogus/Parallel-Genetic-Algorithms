from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml

from pga.core.ga import GAConfig, GAResult, run_sequential
from pga.parallel.island_mp import ( IslandConfig, parse_migration_interval, run_island_multiprocessing,run_islands_serial,)
from pga.parallel.efs import EFSConfig, run_efs, run_efs_process
from pga.parallel.master_worker import ProcessPoolEvaluator, run_master_worker 
from pga.problems.base import Problem
from pga.problems.registry import build_problem
from pga.utils.results import append_csv, row_from_result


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
        backend = par.get("backend", "process")

        if backend == "serial":
            bundled = run_islands_serial(problem, ga_cfg, icfg)
        elif backend == "process":
            bundled = run_island_multiprocessing(problem, ga_cfg, icfg)
        else:
            raise SystemExit(f"unknown parallel.backend {backend!r} for islands (process | serial)")
        
        extra = {
            "n_islands": icfg.n_islands,
            "topology": icfg.topology,
            "migration_interval": icfg.migration_interval,
            "migration_rate": icfg.migration_rate,
            "backend": "island_mp" if backend == "process" else "island_serial",
        }
        return problem, bundled.result, extra

    if model == "efs":
        return _run_efs(cfg, problem, ga_cfg, par)

    raise SystemExit(f"model={model!r} not implemented (sequential, master_worker, island, efs)")


def efs_from_dict(data: dict) -> EFSConfig:
    keys = {"fast_mutation", "slow_mutation", "sub_generations"}
    return EFSConfig(**{k: data[k] for k in keys if k in data})


def _run_efs(cfg: dict, problem: Problem, ga_cfg: GAConfig, par: dict) -> tuple[Problem, GAResult, dict]:
    """Evolving Fast and Slow. ga.generations = generations each of the two GAs runs."""
    efs = efs_from_dict(dict(cfg.get("efs") or {}))
    backend = par.get("backend", "process")

    if backend == "serial":
        out = run_efs(problem, ga_cfg, efs)
    elif backend == "process":
        out = run_efs_process(problem, ga_cfg, efs)
    elif backend == "http":
        from pga.parallel.http_client import run_efs_http

        out = run_efs_http(
            problem, cfg["problem"], cfg.get("problem_params"), ga_cfg, efs, par["fast_url"], par["slow_url"]
        )
    else:
        raise SystemExit(f"unknown parallel.backend {backend!r} for efs (serial | process | http)")

    extra = {
        "backend": f"efs_{backend}",
        "workers": 2,
        **efs.as_dict(),
        "fast_share_mean": float(sum(out.fast_share) / len(out.fast_share)) if out.fast_share else 0.0,
        "best_from_fast": float(out.best_from.count("fast") / len(out.best_from)) if out.best_from else 0.0,
    }
    return problem, out.result, extra


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a GA from a YAML config.")
    parser.add_argument("--config", required=True, type=Path, help="YAML experiment config")
    parser.add_argument("--workers", type=int, default=None, help="override parallel.workers")
    parser.add_argument("--seed", type=int, default=None, help="override ga.seed")
    parser.add_argument("--output", type=Path, default=None, help="append one CSV row")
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
        "generations": result.history[-1].generation if result.history else 0,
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
