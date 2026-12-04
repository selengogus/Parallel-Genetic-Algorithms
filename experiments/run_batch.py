#!/usr/bin/env python3
"""Run a short list of YAML configs with a few seeds. Not the overnight E1–E6 grid."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

import run as exp_run  # noqa: E402
from pga.utils.results import append_csv, row_from_result  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch-run YAML configs into one CSV.")
    parser.add_argument("--batch", type=Path, required=True, help="YAML list of configs + seeds")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "runs.csv")
    args = parser.parse_args(argv)

    spec = yaml.safe_load(args.batch.read_text(encoding="utf-8"))
    seeds = list(spec.get("seeds") or [0])
    configs = [ROOT / p for p in spec["configs"]]
    for cfg_path in configs:
        base = exp_run.load_config(cfg_path)
        for seed in seeds:
            cfg = dict(base)
            cfg.setdefault("ga", {})
            cfg["ga"] = dict(cfg["ga"])
            cfg["ga"]["seed"] = int(seed)
            problem, result, extra = exp_run.run_from_config(cfg)
            append_csv(
                args.output,
                row_from_result(
                    result,
                    problem,
                    config_path=str(cfg_path.relative_to(ROOT)),
                    model=cfg.get("model", "sequential"),
                    extra=extra,
                ),
            )
            print(f"{cfg_path.name} seed={seed} best={result.best_objective:.6g}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
