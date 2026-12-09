from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import campaign

PROBLEMS = ("tsp", "rastrigin", "knapsack")
MAXIMIZE = {"tsp": False, "rastrigin": False, "knapsack": True}
STANDARD = {
    "tsp": {"population_size": 64, "generations": 750, "mutation_prob": 0.8, "tournament_size": 5},
    "rastrigin": {"population_size": 64, "generations": 750, "mutation_prob": 0.01, "tournament_size": 2},
    "knapsack": {"population_size": 128, "generations": 375, "mutation_prob": 0.002, "tournament_size": 2},
}


def best_efs_setting(results: Path, prob: str) -> tuple[dict, dict]:
    """(problem block of the E8 spec, best EFS setting with its mean)."""
    spec = campaign.load_spec(ROOT / "configs" / "experiments" / f"E8_efs_tuning_{prob}.yaml")
    csv_path = results / f"E8_efs_tuning_{prob}.csv"
    if not csv_path.is_file():
        raise SystemExit(f"missing {csv_path}: run E8 first (python experiments/campaign.py configs/experiments/E8_*.yaml)")
    table = campaign.summarise(csv_path)
    table.sort(key=lambda r: r["mean_best"], reverse=MAXIMIZE[prob])
    best = table[0]
    labels = dict(v[0:2] for v in (part.split("=") for part in best["variant"].split("/")))
    setting = {
        "slow_mutation": float(labels["slow_mutation"]),
        "fast_mutation": float(labels["fast_mutation"]),
        "sub_generations": int(labels["sub_generations"]),
        "mean": best["mean_best"],
        "std": best["std_best"],
        "runs": best["runs"],
        "variant": best["variant"],
    }
    return spec["base"], setting


def _ga(prob: str, **override) -> dict:
    return {**STANDARD[prob], "crossover_prob": 0.9, "elitism": 2, **override}


def write(path: Path, header: str, spec: dict) -> None:
    path.write_text(header + yaml.safe_dump(spec, sort_keys=False, width=110, default_flow_style=None, allow_unicode=True))
    print(f"wrote {campaign._rel(path)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--fast-url", default="http://127.0.0.1:8001")
    parser.add_argument("--slow-url", default="http://127.0.0.1:8002")
    parser.add_argument("--specs-dir", type=Path, default=ROOT / "configs" / "experiments",
                        help="where to write E9/E10 (default: configs/experiments)")
    args = parser.parse_args(argv)

    chosen = {}
    problem_blocks = {}
    for prob in PROBLEMS:
        base, setting = best_efs_setting(args.results, prob)
        chosen[prob] = setting
        problem_blocks[prob] = {"problem": base["problem"], "problem_params": base["problem_params"]}
        print(f"{prob:<10} best E8 setting: slow={setting['slow_mutation']:g}  fast={setting['fast_mutation']:g}  "
              f"G_in={setting['sub_generations']}   mean {setting['mean']:.6g} ± {setting['std']:.3g} "
              f"({setting['runs']} runs)")

    def efs_block(prob: str) -> dict:
        s = chosen[prob]
        return {"fast_mutation": s["fast_mutation"], "slow_mutation": s["slow_mutation"],
                "sub_generations": s["sub_generations"]}

    note = "\n".join(
        f"#   {p}: fast={chosen[p]['fast_mutation']:g}, slow={chosen[p]['slow_mutation']:g}, "
        f"G_in={chosen[p]['sub_generations']}  (E8 row '{chosen[p]['variant']}', mean {chosen[p]['mean']:.6g})"
        for p in PROBLEMS
    )

    # E9
    axes = []
    for prob in PROBLEMS:
        g_std = STANDARD[prob]["generations"]
        g_efs = (g_std + 1) // 2
        blk = problem_blocks[prob]
        s = chosen[prob]
        axes += [
            {"label": f"{prob}/standard", "set": {**blk, "model": "sequential", "ga": _ga(prob)}},
            {"label": f"{prob}/ga_slow_rate",
             "set": {**blk, "model": "sequential", "ga": _ga(prob, mutation_prob=s["slow_mutation"])}},
            {"label": f"{prob}/ga_fast_rate",
             "set": {**blk, "model": "sequential", "ga": _ga(prob, mutation_prob=s["fast_mutation"])}},
            {"label": f"{prob}/efs",
             "set": {**blk, "model": "efs", "ga": _ga(prob, generations=g_efs), "efs": efs_block(prob),
                     "parallel": {"backend": "serial"}}},
            {"label": f"{prob}/standard_half",
             "set": {**blk, "model": "sequential", "ga": _ga(prob, generations=g_efs)}},
        ]
    e9 = {
        "name": "E9_efs_quality",
        "description": ("Accuracy of Evolving Fast and Slow vs standard GAs at the same number of evaluations: "
                        "tuned standard GA, GA with only the slow rate, GA with only the fast rate (as in the paper), "
                        "and a standard GA with half the evaluations (what one machine does in the time EFS uses two)."),
        "seeds": 30,
        "base": {"model": "sequential"},
        "axes": [axes],
    }
    write(args.specs_dir / "E9_efs_quality.yaml", f"""# E9 — EFS accuracy vs standard GAs.  (assignment task 4: accuracy; task 5 bonus: islands from E4b)
# GENERATED by experiments/make_efs_specs.py from the best E8 settings:
{note}
# Same number of fitness evaluations for every variant except "standard_half" (half: same wall time as
# EFS on two machines). Quality only (EFS backend serial): any machine. 30 seeds = same seeds as E4/E4b.
""", e9)

    # E10
    cases = [(prob, prob, problem_blocks[prob]) for prob in PROBLEMS]
    cases.append(("rastrigin_costly", "rastrigin",
                  {"problem": "rastrigin", "problem_params": {"n": 30, "eval_cost_ms": 1}}))
    variants = []
    for label, prob, blk in cases:
        efs_ga = _ga(prob, generations=(STANDARD[prob]["generations"] + 1) // 2)
        efs_common = {**blk, "model": "efs", "ga": efs_ga, "efs": efs_block(prob)}
        variants += [
            {"label": f"{label}/standard", "set": {**blk, "model": "sequential", "ga": _ga(prob)}},
            {"label": f"{label}/efs_serial", "set": {**efs_common, "parallel": {"backend": "serial"}}},
            {"label": f"{label}/efs_process", "set": {**efs_common, "parallel": {"backend": "process"}}},
            {"label": f"{label}/efs_http", "set": {**efs_common, "parallel": {
                "backend": "http", "fast_url": args.fast_url, "slow_url": args.slow_url}}},
        ]
    e10 = {
        "name": "E10_efs_speed",
        "description": ("Speed of EFS: both GAs in one process, in two local processes, and on two FastAPI workers "
                        "(fast + slow), vs the tuned standard GA, at the same number of evaluations."),
        "seeds": 3,
        "base": {"model": "sequential"},
        "axes": [variants],
    }
    write(args.specs_dir / "E10_efs_speed.yaml", f"""# E10 — EFS speed.  (assignment tasks 2 + 4: FastAPI distribution, speed)
# TIMING EXPERIMENT: run on your own machine, alone (nothing else heavy running).
# BEFORE running, start the fast and slow FastAPI workers in another terminal:
#     python experiments/launch_workers.py --n 2          # → {args.fast_url} (fast), {args.slow_url} (slow)
# On several machines: start one worker per machine with --host 0.0.0.0 and regenerate this file with
#     python experiments/make_efs_specs.py --fast-url http://<ip1>:8001 --slow-url http://<ip2>:8001
# GENERATED by experiments/make_efs_specs.py from the best E8 settings:
{note}
""", e10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
