from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import yaml
import run as exp_run

FIELDS = [
    "experiment",
    "variant",
    "seed",
    "problem",
    "model",
    "backend",
    "workers",
    "n_islands",
    "topology",
    "migration_interval",
    "migration_rate",
    "population_size",
    "generations",
    "crossover_prob",
    "mutation_prob",
    "tournament_size",
    "elitism",
    "eval_cost_ms",
    "best_objective",
    "known_optimum",
    "gap_percent",
    "n_evaluations",
    "wall_seconds",
    "phi",
    "eval_overhead_seconds",
    "startup_seconds",
    "overrides",
    "cpu_count",
    "machine",
    "python",
    "timestamp",
    "extra",
]

# run.py "extra" keys that already have their own column
_EXTRA_IN_COLUMNS = {"backend", "workers", "n_islands", "topology", "migration_interval", "migration_rate"}

# ** READING EXPERIMENT SPECS **

def set_dotted(cfg: dict, key: str, value) -> None:
    parts = key.split(".")
    node = cfg
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = copy.deepcopy(value)


def get_dotted(cfg: dict, key: str, default=None):
    node = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def _fmt_value(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def load_spec(path: Path) -> dict:
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "base"):
        if key not in spec:
            raise SystemExit(f"{path}: spec needs '{key}'")
    if isinstance(spec["base"], str):
        spec["base"] = exp_run.load_config(ROOT / spec["base"])
    return spec


def spec_seeds(spec: dict) -> list[int]:
    seeds = spec.get("seeds", 5)
    if isinstance(seeds, int):
        return list(range(1, seeds + 1))
    return [int(s) for s in seeds]


def spec_variants(spec: dict) -> list[tuple[str, dict, dict]]:
    """All combinations of the axes: (label, full config, overrides)."""
    axes = [list(axis) for axis in spec.get("axes") or []]
    for key, values in (spec.get("grid") or {}).items():
        short = key.split(".")[-1]
        axes.append([{"label": f"{short}={_fmt_value(v)}", "set": {key: v}} for v in values])
    if not axes:
        axes = [[{"label": "base", "set": {}}]]
    variants = []
    for combo in itertools.product(*axes):
        cfg = copy.deepcopy(spec["base"])
        overrides: dict = {}
        for option in combo:
            for key, value in (option.get("set") or {}).items():
                set_dotted(cfg, key, value)
                overrides[key] = value
        label = "/".join(str(o["label"]) for o in combo)
        variants.append((label, cfg, overrides))
    return variants


def apply_quick(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    g = int(get_dotted(cfg, "ga.generations", 100))
    set_dotted(cfg, "ga.generations", max(5, g // 10))
    return cfg


# ** RUNNING ** 

def _gap(best: float, optimum, maximize: bool):
    if optimum is None:
        return ""
    denom = abs(optimum) if optimum != 0 else 1.0
    return ((optimum - best) if maximize else (best - optimum)) / denom * 100.0


def run_one(name: str, label: str, cfg: dict, overrides: dict, seed: int) -> dict:
    cfg = copy.deepcopy(cfg)
    set_dotted(cfg, "ga.seed", int(seed))
    problem, result, extra = exp_run.run_from_config(cfg)
    t = result.timings or {}
    ga = result.config
    opt = getattr(problem, "known_optimum", None)
    model = cfg.get("model", "sequential")
    return {
        "experiment": name,
        "variant": label,
        "seed": seed,
        "problem": result.problem_name,
        "model": model,
        "backend": extra.get("backend", "" if model != "sequential" else "serial"),
        "workers": extra.get("workers", ""),
        "n_islands": extra.get("n_islands", ""),
        "topology": extra.get("topology", ""),
        "migration_interval": "" if model != "island" else (extra.get("migration_interval") or "inf"),
        "migration_rate": extra.get("migration_rate", ""),
        "population_size": ga.population_size,
        "generations": ga.generations,
        "crossover_prob": ga.crossover_prob,
        "mutation_prob": ga.mutation_prob,
        "tournament_size": ga.tournament_size,
        "elitism": ga.elitism,
        "eval_cost_ms": get_dotted(cfg, "problem_params.eval_cost_ms", 0) or 0,
        "best_objective": result.best_objective,
        "known_optimum": "" if opt is None else opt,
        "gap_percent": _gap(result.best_objective, opt, bool(getattr(problem, "maximize", False))),
        "n_evaluations": result.n_evaluations,
        "wall_seconds": result.wall_seconds,
        "phi": t.get("phi", ""),
        "eval_overhead_seconds": t.get("eval_overhead_seconds", ""),
        "startup_seconds": t.get("startup_seconds", ""),
        "overrides": json.dumps(overrides, sort_keys=True, default=str),
        "cpu_count": os.cpu_count(),
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "extra": json.dumps({k: v for k, v in extra.items() if k not in _EXTRA_IN_COLUMNS}, sort_keys=True, default=str),
    }


def done_runs(csv_path: Path) -> set[tuple[str, int]]:
    if not csv_path.is_file():
        return set()
    with csv_path.open(encoding="utf-8", newline="") as fh:
        return {(row["variant"], int(row["seed"])) for row in csv.DictReader(fh)}


def append_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.is_file()
    fields = FIELDS
    if not new:
        with csv_path.open(encoding="utf-8", newline="") as fh:
            fields = next(csv.reader(fh), FIELDS) or FIELDS
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


# ** SUMMARY PER VARIANT **

def summarise(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    order: list[str] = []
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if row["variant"] not in groups:
            order.append(row["variant"])
            groups[row["variant"]] = []
        groups[row["variant"]].append(row)
    table = []
    for label in order:
        rs = groups[label]
        best = [float(r["best_objective"]) for r in rs]
        wall = [float(r["wall_seconds"]) for r in rs]
        gaps = [float(r["gap_percent"]) for r in rs if r["gap_percent"] not in ("", None)]
        maximize = rs[0]["problem"].startswith("knapsack")
        table.append(
            {
                "variant": label,
                "runs": len(rs),
                "mean_best": statistics.mean(best),
                "std_best": statistics.stdev(best) if len(best) > 1 else 0.0,
                "median_best": statistics.median(best),
                "best_of_all": max(best) if maximize else min(best),
                "mean_gap_percent": statistics.mean(gaps) if gaps else math.nan,
                "mean_wall_seconds": statistics.mean(wall),
                "std_wall_seconds": statistics.stdev(wall) if len(wall) > 1 else 0.0,
            }
        )
    return table


def write_summary(table: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def print_summary(table: list[dict]) -> None:
    width = max(len(r["variant"]) for r in table)
    print(f"{'variant':<{width}}  {'runs':>4}  {'mean ± std':>24}  {'median':>11}  {'best':>11}  {'gap %':>7}  {'time [s]':>9}")
    for r in table:
        ms = f"{r['mean_best']:.6g} ± {r['std_best']:.3g}"
        gap = "" if math.isnan(r["mean_gap_percent"]) else f"{r['mean_gap_percent']:.2f}"
        print(
            f"{r['variant']:<{width}}  {r['runs']:>4}  {ms:>24}  {r['median_best']:>11.6g}  "
            f"{r['best_of_all']:>11.6g}  {gap:>7}  {r['mean_wall_seconds']:>9.3f}"
        )


# ** CLI **

def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def run_spec(path: Path, *, quick: bool, fresh: bool, out_dir: Path) -> Path:
    spec = load_spec(path)
    name = spec["name"]
    seeds = spec_seeds(spec)
    variants = spec_variants(spec)

    if quick:
        seeds = seeds[:2]
        variants = [(label, apply_quick(cfg), ov) for label, cfg, ov in variants]
        out_dir = out_dir / "quick"
    csv_path = out_dir / f"{name}.csv"

    if fresh and csv_path.exists():
        csv_path.unlink()

    done = done_runs(csv_path)
    todo = [(label, cfg, ov, s) for label, cfg, ov in variants for s in seeds if (label, s) not in done]
    total = len(variants) * len(seeds)
    print(f"\n=== {name}: {len(variants)} variants × {len(seeds)} seeds = {total} runs "
          f"({total - len(todo)} already done) → {_rel(csv_path)}")
    if spec.get("description"):
        print(spec["description"].strip())

    t0 = time.time()
    for i, (label, cfg, ov, seed) in enumerate(todo, 1):
        row = run_one(name, label, cfg, ov, seed)
        append_row(csv_path, row)
        elapsed = time.time() - t0
        eta = elapsed / i * (len(todo) - i)
        print(
            f"[{i}/{len(todo)}] {label} seed={seed} best={row['best_objective']:.6g} "
            f"t={row['wall_seconds']:.2f}s  (eta {eta / 60:.1f} min)",
            flush=True,
        )

    if csv_path.is_file():
        table = summarise(csv_path)
        summary_path = csv_path.with_name(f"{name}_summary.csv")
        write_summary(table, summary_path)
        print()
        print_summary(table)
        print(f"summary → {_rel(summary_path)}")

    return csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("specs", nargs="+", type=Path, help="experiment spec files")
    parser.add_argument("--quick", action="store_true", help="2 seeds, 1/10 generations, into results/quick/")
    parser.add_argument("--fresh", action="store_true", help="delete existing results for these specs first")
    parser.add_argument("--list", action="store_true", help="only print how many runs each spec has")
    parser.add_argument("--out", type=Path, default=ROOT / "results")

    args = parser.parse_args(argv)

    if args.list:
        grand = 0
        for path in args.specs:
            spec = load_spec(path)
            n = len(spec_variants(spec)) * len(spec_seeds(spec))
            grand += n
            print(f"{spec['name']:<28} {n:>6} runs   {spec.get('where', '')}")

        print(f"{'total':<28} {grand:>6} runs")

        return 0
    
    for path in args.specs:
        run_spec(path, quick=args.quick, fresh=args.fresh, out_dir=args.out)
        
    return 0


if __name__ == "__main__":
    raise SystemExit(main())