from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
import yaml
import importlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

campaign = importlib.import_module("campaign")
exp_run = importlib.import_module("run") 


def test_dotted_keys():
    cfg = {"ga": {"seed": 1}}
    campaign.set_dotted(cfg, "ga.mutation_prob", 0.3)
    campaign.set_dotted(cfg, "island.n_islands", 4)

    assert cfg == {"ga": {"seed": 1, "mutation_prob": 0.3}, "island": {"n_islands": 4}}
    assert campaign.get_dotted(cfg, "island.n_islands") == 4
    assert campaign.get_dotted(cfg, "island.missing", "x") == "x"


def test_variants_are_cartesian_product():
    spec = {
        "name": "t",
        "base": {"model": "sequential", "problem": "rastrigin", "ga": {"generations": 10}},
        "axes": [[{"label": "a", "set": {"ga.population_size": 10}}, {"label": "b", "set": {"ga.population_size": 20}}]],
        "grid": {"ga.mutation_prob": [0.1, 0.2], "ga.tournament_size": [2, 3, 5]},
    }
    variants = campaign.spec_variants(spec)
    assert len(variants) == 2 * 2 * 3

    label, cfg, overrides = variants[0]
    assert label == "a/mutation_prob=0.1/tournament_size=2"
    assert cfg["ga"] == {"generations": 10, "population_size": 10, "mutation_prob": 0.1, "tournament_size": 2}
    assert overrides == {"ga.population_size": 10, "ga.mutation_prob": 0.1, "ga.tournament_size": 2}
    assert spec["base"]["ga"] == {"generations": 10}  # base is not modified


def test_seeds_and_quick():
    assert campaign.spec_seeds({"seeds": 3}) == [1, 2, 3]
    assert campaign.spec_seeds({"seeds": [7, 9]}) == [7, 9]
    assert campaign.apply_quick({"ga": {"generations": 400}})["ga"]["generations"] == 40


def _tiny_spec(tmp_path: Path) -> Path:
    spec = {
        "name": "T_tiny",
        "seeds": 2,
        "base": {
            "model": "sequential",
            "problem": "knapsack",
            "problem_params": {"n": 15, "instance_seed": 1},
            "ga": {"population_size": 8, "generations": 4, "elitism": 1},
        },
        "axes": [
            [
                {"label": "seq", "set": {"model": "sequential"}},
                {"label": "island2", "set": {"model": "island", "island": {"n_islands": 2, "migration_interval": 2, "migration_rate": 1}, "parallel.backend": "serial"}},
            ]
        ],
    }
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


def test_run_spec_writes_csv_resumes_and_summarises(tmp_path):
    spec_path = _tiny_spec(tmp_path)
    out = tmp_path / "results"
    csv_path = campaign.run_spec(spec_path, quick=False, fresh=False, out_dir=out)
    with csv_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 4
    assert {r["variant"] for r in rows} == {"seq", "island2"}
    assert all(r["gap_percent"] != "" for r in rows)

    island = [r for r in rows if r["variant"] == "island2"][0]
    assert island["n_islands"] == "2" and island["backend"] == "island_serial"

    campaign.run_spec(spec_path, quick=False, fresh=False, out_dir=out)
    with csv_path.open(newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 4

    summary = csv_path.with_name("T_tiny_summary.csv")
    with summary.open(newline="") as fh:
        table = list(csv.DictReader(fh))

    assert [r["variant"] for r in table] == ["seq", "island2"]
    assert all(r["runs"] == "2" for r in table)


@pytest.mark.parametrize("topology", ["ring", "fully_connected"])
def test_run_py_serial_island_backend_matches_process(topology):
    cfg = {
        "model": "island",
        "problem": "rastrigin",
        "problem_params": {"n": 4},
        "ga": {"population_size": 12, "generations": 6, "elitism": 1, "seed": 2},
        "island": {"n_islands": 3, "migration_interval": 2, "migration_rate": 1, "topology": topology},
    }
    _, proc, extra_p = exp_run.run_from_config({**cfg, "parallel": {"backend": "process"}})
    _, ser, extra_s = exp_run.run_from_config({**cfg, "parallel": {"backend": "serial"}})

    assert proc.best_objective == ser.best_objective
    assert extra_p["backend"] == "island_mp" and extra_s["backend"] == "island_serial"


def test_spec_files_are_valid():
    specs = sorted((ROOT / "configs" / "experiments").glob("E*.yaml"))
    assert specs, "no experiment specs found"
    for path in specs:
        spec = campaign.load_spec(path)
        variants = campaign.spec_variants(spec)
        assert variants and campaign.spec_seeds(spec)
        for _, cfg, _ in variants:
            assert cfg.get("problem") in {"tsp", "rastrigin", "knapsack"}
            exp_run.ga_from_dict(cfg.get("ga", {})).validate()
