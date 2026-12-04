#!/usr/bin/env python3
"""Summarise results CSV: table, optional plot, Wilcoxon if SciPy is present.

Not a 30-run campaign. Point this at whatever ``run.py --output`` wrote.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _f(value: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        x = float(value)
    except ValueError:
        return None
    if math.isnan(x):
        return None
    return x


def summarise(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    times: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        key = (row.get("model", ""), row.get("problem", ""))
        obj = _f(row.get("best_objective", ""))
        wall = _f(row.get("wall_seconds", ""))
        if obj is not None:
            groups[key].append(obj)
        if wall is not None:
            times[key].append(wall)
    table = []
    for key in sorted(groups):
        xs = groups[key]
        mean = sum(xs) / len(xs)
        var = sum((x - mean) ** 2 for x in xs) / len(xs)
        table.append(
            {
                "model": key[0],
                "problem": key[1],
                "n": len(xs),
                "mean_best": mean,
                "std_best": math.sqrt(var),
                "best": min(xs),
                "mean_wall": (sum(times[key]) / len(times[key])) if times[key] else float("nan"),
            }
        )
    return table


def _print_table(table: list[dict]) -> None:
    if not table:
        print("no rows")
        return
    headers = ["model", "problem", "n", "mean_best", "std_best", "best", "mean_wall"]
    print("  ".join(f"{h:>12}" for h in headers))
    for row in table:
        print(
            f"{row['model']:>12}  {row['problem']:>12}  {row['n']:>12}  "
            f"{row['mean_best']:>12.6g}  {row['std_best']:>12.6g}  "
            f"{row['best']:>12.6g}  {row['mean_wall']:>12.6g}"
        )


def _plot(table: list[dict], out: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skip plot", file=sys.stderr)
        return
    labels = [f"{r['model']}\n{r['problem']}" for r in table]
    means = [r["mean_best"] for r in table]
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(labels)), 4))
    ax.bar(range(len(means)), means, color="#3b6d9c")
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    ax.set_ylabel("mean best objective")
    ax.set_title("GA models (Phase 4 smoke, not E1–E6)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def _wilcoxon(rows: list[dict]) -> None:
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        print("scipy not installed; skip Wilcoxon / Mann–Whitney")
        return
    by_model: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        obj = _f(row.get("best_objective", ""))
        if obj is not None:
            by_model[row.get("model", "")].append(obj)
    models = [m for m, xs in by_model.items() if len(xs) >= 2]
    if len(models) < 2:
        print("need two models with n>=2 for a rank test")
        return
    a, b = models[0], models[1]
    stat, p = mannwhitneyu(by_model[a], by_model[b], alternative="two-sided")
    print(f"Mann–Whitney {a} vs {b}: U={stat:.4g} p={p:.4g} (α=0.05)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse experiment CSV rows.")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "runs.csv")
    parser.add_argument("--plot", type=Path, default=None, help="optional PNG path")
    args = parser.parse_args(argv)
    if not args.results.is_file():
        raise SystemExit(f"no results file: {args.results}")
    rows = _read_rows(args.results)
    table = summarise(rows)
    _print_table(table)
    if args.plot is not None:
        _plot(table, args.plot)
    _wilcoxon(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
