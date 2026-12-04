"""Phase 4: run.py writes one CSV row; analyze summarises it."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_py_appends_csv_row(tmp_path: Path):
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        """
model: sequential
problem: rastrigin
problem_params:
  n: 3
ga:
  population_size: 8
  generations: 2
  crossover_prob: 0.9
  mutation_prob: 0.1
  tournament_size: 2
  elitism: 1
  seed: 0
""",
        encoding="utf-8",
    )
    out = tmp_path / "runs.csv"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "run.py"), "--config", str(cfg), "--output", str(out)],
        check=True,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert out.is_file()
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["model"] == "sequential"
    assert rows[0]["problem"] == "rastrigin_n3"
    assert rows[0]["seed"] == "0"
    assert float(rows[0]["best_objective"]) >= 0.0
    assert "best_objective" in proc.stdout


def test_run_py_island_smoke(tmp_path: Path):
    cfg = tmp_path / "island.yaml"
    cfg.write_text(
        """
model: island
problem: rastrigin
problem_params:
  n: 3
ga:
  population_size: 8
  generations: 2
  crossover_prob: 0.9
  mutation_prob: 0.1
  tournament_size: 2
  elitism: 1
  seed: 2
island:
  n_islands: 2
  migration_interval: 1
  migration_rate: 1
  topology: ring
""",
        encoding="utf-8",
    )
    out = tmp_path / "runs.csv"
    subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "run.py"), "--config", str(cfg), "--output", str(out)],
        check=True,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert rows[0]["model"] == "island"
    assert rows[0]["n_islands"] == "2"
    assert rows[0]["topology"] == "ring"


def test_analyze_prints_table(tmp_path: Path):
    csv_path = tmp_path / "runs.csv"
    csv_path.write_text(
        "timestamp,config,model,problem,seed,population_size,generations,"
        "best_objective,best_fitness,known_optimum,gap,n_evaluations,wall_seconds,"
        "backend,workers,n_islands,topology,migration_interval,migration_rate\n"
        "t,,sequential,rastrigin_n3,0,8,2,1.0,-1.0,0,100,10,0.1,,,,,,\n"
        "t,,island,rastrigin_n3,0,8,2,0.5,-0.5,0,50,10,0.2,,2,ring,1,1\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "analyze.py"), "--results", str(csv_path)],
        check=True,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert "sequential" in proc.stdout
    assert "island" in proc.stdout
