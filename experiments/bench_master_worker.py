#!/usr/bin/env python3
"""Quick Model A speedup check (a preview of experiment E2, README §6).

Runs the sequential GA once (T₁), then the master–worker GA for each p, and
prints time, speedup S(p) = T₁/T_p, efficiency E(p) = S(p)/p, the Amdahl
bound from the measured φ, and whether the result equals the sequential one.

    python experiments/bench_master_worker.py --config configs/rastrigin_mw_costly.yaml --workers 1 2 4
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run import load_config, run_from_config  # noqa: E402


def amdahl(phi: float, p: int) -> float:
    return 1.0 / ((1.0 - phi) + phi / p)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    seq_cfg = copy.deepcopy(cfg)
    seq_cfg["model"] = "sequential"
    _, seq, _ = run_from_config(seq_cfg)
    t1 = seq.wall_seconds
    phi = seq.timings["phi"]

    mw_cfg = copy.deepcopy(cfg)
    mw_cfg["model"] = "master_worker"
    print(f"problem={seq.problem_name}  N={seq.config.population_size}  G={seq.config.generations}")
    print(f"sequential: T1={t1:.3f}s  φ={phi:.3f}  best={seq.best_objective:g}\n")
    header = f"{'p':>3} {'T_p [s]':>9} {'S(p)':>6} {'E(p)':>6} {'Amdahl':>7} {'overhead':>9}  same?"
    print(header)
    print("-" * len(header))
    for p in args.workers:
        _, res, _ = run_from_config(mw_cfg, workers=p)
        s = t1 / res.wall_seconds
        same = res.best_objective == seq.best_objective and [h.best_objective for h in res.history] == [
            h.best_objective for h in seq.history
        ]
        print(
            f"{p:>3} {res.wall_seconds:>9.3f} {s:>6.2f} {s / p:>6.2f} {amdahl(phi, p):>7.2f}"
            f" {res.timings['eval_overhead_seconds']:>8.3f}s  {'yes' if same else 'NO'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
