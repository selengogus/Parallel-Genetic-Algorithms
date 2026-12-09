from __future__ import annotations

import csv
import importlib
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from pga.core.ga import GAConfig, initialize_population, run_sequential
from pga.core.population import Population
from pga.parallel.efs import (
    EFSConfig,
    call_seed,
    equal_budget_generations,
    evolve_from,
    merge_top_n,
    run_efs,
    run_efs_process,
    sub_generation_plan,
)
from pga.problems.knapsack import Correlation, KnapsackProblem
from pga.problems.rastrigin import RastriginProblem
from pga.problems.registry import build_problem
from pga.problems.tsp import TSPProblem
from pga.utils.seeding import make_rng

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
exp_run = importlib.import_module("run")
campaign = importlib.import_module("campaign")
make_specs = importlib.import_module("make_efs_specs")

CFG = GAConfig(population_size=16, generations=12, elitism=1, seed=5)
EFS = EFSConfig(fast_mutation=0.6, slow_mutation=0.05, sub_generations=4)


def _problems():
    return [
        RastriginProblem(n=5),
        TSPProblem.random_euclidean(12, make_rng(3)),
        KnapsackProblem.from_generator(25, make_rng(4), correlation=Correlation.WEAKLY),
    ]


def _same(a, b) -> None:
    assert a.best_objective == b.best_objective
    assert np.array_equal(a.best_chromosome, b.best_chromosome)
    assert a.n_evaluations == b.n_evaluations
    assert [h.best_objective for h in a.history] == [h.best_objective for h in b.history]


@pytest.mark.parametrize("g,k,expected", [(25, 10, [10, 10, 5]), (20, 5, [5, 5, 5, 5]), (3, 10, [3]), (0, 4, [])])
def test_sub_generation_plan(g, k, expected):
    assert sub_generation_plan(g, k) == expected


def test_call_seeds_are_distinct_and_reproducible():
    seeds = {call_seed(1, i, role) for i in range(5) for role in ("fast", "slow")}
    assert len(seeds) == 10
    assert call_seed(1, 3, "fast") == call_seed(1, 3, "fast")
    assert call_seed(1, 3, "fast") != call_seed(2, 3, "fast")


@pytest.mark.parametrize(
    "cfg",
    [
        EFSConfig(fast_mutation=1.2),
        EFSConfig(slow_mutation=-0.1),
        EFSConfig(fast_mutation=0.1, slow_mutation=0.5),
        EFSConfig(sub_generations=0),
    ],
)
def test_invalid_efs_config(cfg):
    with pytest.raises(ValueError):
        cfg.validate(CFG)


def test_merge_keeps_best_n_and_counts_fast():
    problem = RastriginProblem(n=1)
    def pop(values):
        v = np.asarray(values, float)
        return Population([np.array([x]) for x in v], v, problem.fitness_many(v))
    merged, from_fast = merge_top_n(problem, pop([5.0, 1.0, 9.0]), pop([2.0, 0.5, 7.0]), 3)
    assert sorted(merged.objectives.tolist()) == [0.5, 1.0, 2.0]
    assert from_fast == 1
    assert len(merged) == 3


def test_merge_ties_prefer_fast_and_are_deterministic():
    problem = RastriginProblem(n=1)
    fast = Population([np.array([1.0])], np.array([3.0]), problem.fitness_many(np.array([3.0])))
    slow = Population([np.array([2.0])], np.array([3.0]), problem.fitness_many(np.array([3.0])))
    merged, from_fast = merge_top_n(problem, fast, slow, 1)
    assert from_fast == 1 and merged.chromosomes[0][0] == 1.0


def test_evolve_from_does_not_change_input_and_counts_evaluations():
    problem = RastriginProblem(n=4)
    pop = initialize_population(problem, CFG, make_rng(0))
    before = pop.copy()
    out, n_eval, seconds = evolve_from(problem, pop, CFG, 6, seed=11)
    assert n_eval == 6 * (CFG.population_size - CFG.elitism)
    assert len(out) == CFG.population_size and seconds >= 0
    assert all(np.array_equal(a, b) for a, b in zip(pop.chromosomes, before.chromosomes))
    assert out.best_fitness() >= pop.best_fitness()  # elitism keeps the best


@pytest.mark.parametrize("problem", _problems(), ids=lambda p: p.name)
def test_efs_budget_history_and_best_never_lost(problem):
    out = run_efs(problem, CFG, EFS)
    r = out.result
    n, e = CFG.population_size, CFG.elitism
    assert r.n_evaluations == n + 2 * CFG.generations * (n - e)
    assert [h.generation for h in r.history] == [0, 4, 8, 12]
    best = [h.best_fitness for h in r.history]
    assert all(b >= a - 1e-12 for a, b in zip(best, best[1:]))
    assert len(out.fast_share) == 3 and all(0 <= s <= 1 for s in out.fast_share)
    assert set(out.best_from) <= {"fast", "slow"}


def test_equal_budget_with_standard_ga():
    problem = RastriginProblem(n=4)
    std = GAConfig(population_size=16, generations=20, elitism=1, seed=1)
    g = equal_budget_generations(std.generations, std.population_size, std.elitism)
    efs = run_efs(problem, GAConfig(population_size=16, generations=g, elitism=1, seed=1), EFS).result
    assert efs.n_evaluations == run_sequential(problem, std).n_evaluations


def test_same_seed_same_result():
    problem = TSPProblem.random_euclidean(10, make_rng(1))
    _same(run_efs(problem, CFG, EFS).result, run_efs(problem, CFG, EFS).result)


@pytest.mark.parametrize("problem", _problems(), ids=lambda p: p.name)
def test_process_backend_equals_serial(problem):
    _same(run_efs_process(problem, CFG, EFS).result, run_efs(problem, CFG, EFS).result)


def test_run_py_efs_model():
    cfg = {
        "model": "efs",
        "problem": "knapsack",
        "problem_params": {"n": 20, "instance_seed": 1},
        "ga": {"population_size": 12, "generations": 6, "elitism": 1, "seed": 2},
        "efs": {"fast_mutation": 0.3, "slow_mutation": 0.02, "sub_generations": 3},
        "parallel": {"backend": "serial"},
    }
    _, res, extra = exp_run.run_from_config(cfg)
    assert extra["backend"] == "efs_serial" and extra["workers"] == 2
    assert extra["fast_mutation"] == 0.3 and extra["sub_generations"] == 3
    assert 0.0 <= extra["fast_share_mean"] <= 1.0 and 0.0 <= extra["best_from_fast"] <= 1.0
    _, res_p, _ = exp_run.run_from_config({**cfg, "parallel": {"backend": "process"}})
    assert res.best_objective == res_p.best_objective


def test_campaign_keeps_old_csv_columns(tmp_path):
    path = tmp_path / "old.csv"
    old_fields = [f for f in campaign.FIELDS if f != "extra"]
    with path.open("w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=old_fields).writeheader()
    campaign.append_row(path, {**{f: "x" for f in campaign.FIELDS}, "extra": "{}"})
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == old_fields and None not in rows[0]


def test_make_efs_specs_from_e8(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    for prob, good in (("tsp", "slow_mutation=0.4/fast_mutation=1/sub_generations=5"),
                       ("rastrigin", "slow_mutation=0.01/fast_mutation=0.2/sub_generations=20"),
                       ("knapsack", "slow_mutation=0.002/fast_mutation=0.05/sub_generations=1")):
        better = 1.0 if prob != "knapsack" else 9.0  # knapsack maximises
        worse = 5.0 if prob != "knapsack" else 2.0
        with (results / f"E8_efs_tuning_{prob}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["variant", "seed", "problem", "best_objective", "wall_seconds", "gap_percent"])
            w.writeheader()
            for seed in (1, 2):
                w.writerow({"variant": good, "seed": seed, "problem": prob, "best_objective": better,
                            "wall_seconds": 1, "gap_percent": ""})
                w.writerow({"variant": "slow_mutation=0.1/fast_mutation=0.8/sub_generations=1", "seed": seed,
                            "problem": prob, "best_objective": worse, "wall_seconds": 1, "gap_percent": ""})
    specs = tmp_path / "specs"
    specs.mkdir()
    make_specs.main(["--results", str(results), "--specs-dir", str(specs)])

    e9 = campaign.load_spec(specs / "E9_efs_quality.yaml")
    variants = {label: cfg for label, cfg, _ in campaign.spec_variants(e9)}
    assert len(variants) == 15
    assert variants["tsp/efs"]["efs"] == {"fast_mutation": 1.0, "slow_mutation": 0.4, "sub_generations": 5}
    assert variants["tsp/efs"]["ga"]["generations"] == 375 and variants["tsp/standard"]["ga"]["generations"] == 750
    assert variants["knapsack/efs"]["efs"]["sub_generations"] == 1
    assert variants["rastrigin/ga_fast_rate"]["ga"]["mutation_prob"] == 0.2

    e10 = campaign.load_spec(specs / "E10_efs_speed.yaml")
    labels = [label for label, _, _ in campaign.spec_variants(e10)]
    assert "rastrigin_costly/efs_http" in labels and len(labels) == 16


# FASTAPI
fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from pga.parallel.http_worker import create_app  # noqa: E402


def test_efs_endpoint_errors_and_result():
    client = TestClient(create_app())
    body = {"problem_id": "nope", "chromosomes": [[0.0]], "objectives": [1.0], "ga": {}, "generations": 1, "seed": 0}
    assert client.post("/efs/evolve", json=body).status_code == 404
    pid = client.post("/setup", json={"problem": "rastrigin", "params": {"n": 3}}).json()["problem_id"]
    bad = {**body, "problem_id": pid, "chromosomes": [[0.0, 0.0, 0.0]], "objectives": [1.0, 2.0]}
    assert client.post("/efs/evolve", json=bad).status_code == 422
    problem = build_problem("rastrigin", {"n": 3})
    pop = initialize_population(problem, GAConfig(population_size=6), make_rng(0))
    ok = {"problem_id": pid, "chromosomes": [c.tolist() for c in pop.chromosomes],
          "objectives": pop.objectives.tolist(), "ga": {"population_size": 6, "elitism": 1, "mutation_prob": 0.3},
          "generations": 3, "seed": 7}
    r = client.post("/efs/evolve", json=ok)
    assert r.status_code == 200
    data = r.json()
    assert len(data["chromosomes"]) == 6 and data["n_evaluations"] == 3 * 5
    expected, _, _ = evolve_from(problem, pop, GAConfig(population_size=6, elitism=1, mutation_prob=0.3), 3, 7)
    assert data["objectives"] == pytest.approx(expected.objectives.tolist())


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def fast_slow_workers():
    uvicorn = pytest.importorskip("uvicorn")
    servers, urls = [], []
    for _ in range(2):
        port = _free_port()
        server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="error"))
        threading.Thread(target=server.run, daemon=True).start()
        servers.append(server)
        urls.append(f"http://127.0.0.1:{port}")
    deadline = time.time() + 10
    while not all(s.started for s in servers):
        if time.time() > deadline:
            pytest.fail("uvicorn did not start")
        time.sleep(0.05)
    yield urls
    for s in servers:
        s.should_exit = True


@pytest.mark.parametrize(
    "kind,params",
    [("rastrigin", {"n": 5}), ("tsp", {"instance": "random", "n": 12, "instance_seed": 5}), ("knapsack", {"n": 20, "instance_seed": 2})],
)
def test_http_backend_equals_serial(fast_slow_workers, kind, params):
    from pga.parallel.http_client import run_efs_http

    problem = build_problem(kind, params)
    fast_url, slow_url = fast_slow_workers
    res = run_efs_http(problem, kind, params, CFG, EFS, fast_url, slow_url).result
    _same(res, run_efs(problem, CFG, EFS).result)
