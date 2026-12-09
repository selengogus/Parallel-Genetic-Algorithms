# Parallel Genetic Algorithms

Running genetic algorithms (GAs) in parallel on multiple processors/machines and applying them to three optimization problems.

---

## 1. Project overview

A genetic algorithm is a population-based metaheuristic: it keeps a set of candidate solutions, selects good ones, recombines and mutates them, and repeats for many generations. GAs are **naturally parallel** because:

- every individual's fitness can be evaluated independently, and
- the population can be split into sub-populations that evolve on their own.

This project will:

1. implement a **sequential GA** as the baseline,
2. implement **Evolving Fast and Slow (EFS)** — the course's main task: two parallel GAs with a high
   ("fast") and a low ("slow") mutation rate, run on separate machines through FastAPI and merged by a master,
3. implement **two classic parallel GA models**: master–worker (global) and island (coarse-grained, the bonus comparison),
4. apply all versions to **three optimization problems** with different encodings,
5. measure **performance** (speedup, efficiency, scalability) and **solution quality**, and compare the models.

### Research questions

- **RQ1 – Speed:** How much faster do the parallel models run as the number of processors `p` grows (speedup, efficiency)?
- **RQ2 – Quality:** Does parallelization change solution quality? (The island model changes the search dynamics itself, not only the speed.)
- **RQ3 – Problem dependence:** How does the cost of the fitness function affect which parallel model works best?
- **RQ4 – Island parameters:** How do migration interval, migration rate and topology affect quality and speed?
- **RQ5 – EFS:** Does combining a fast and a slow GA beat standard GAs (accuracy and speed), and how does it compare with islands?

---

## 2. Formal definitions

### 2.1 Optimization problem

An optimization problem is a pair `(S, f)` where `S` is the search space and `f : S → ℝ` is the objective. We look for

```
x* = argmin_{x ∈ S} f(x)      (or argmax, for maximization problems)
```

Constraints restrict `S` to a feasible subset `F ⊆ S`.

### 2.2 Genetic algorithm

A GA is the tuple

```
GA = (Enc, P₀, N, fit, Sel, Cx, Mut, Rep, p_c, p_m, Stop)
```

| Symbol | Meaning |
|---|---|
| `Enc` | encoding: how a solution is represented as a chromosome (real vector, permutation, bit string) |
| `N` | population size |
| `P₀` | initial population (random or heuristic) |
| `fit` | fitness function derived from `f` (plus penalty or repair for constraints) |
| `Sel` | selection operator (tournament selection, size `k`) |
| `Cx` | crossover operator, applied with probability `p_c` |
| `Mut` | mutation operator, applied with probability `p_m` |
| `Rep` | replacement strategy (generational + elitism `e`) |
| `Stop` | stopping criterion (max generations `G`, or max fitness evaluations, or time limit) |

**Generic loop (sequential GA):**

```
P ← initialize(N)
evaluate(P)
for g = 1 … G:
    parents   ← Sel(P)
    offspring ← Mut(Cx(parents, p_c), p_m)
    evaluate(offspring)                 ← most expensive step, parallelized in Model A
    P ← Rep(P, offspring, elitism e)
return best(P)
```

### 2.3 Parallel models

**Model A — Master–worker (global parallel GA)**
One population. The master runs selection, crossover and mutation; fitness evaluation is split across `p` workers.

- Search behaviour is **identical** to the sequential GA (same results for the same seed); only speed changes.
- Expected speedup is limited by Amdahl's law:
  `S(p) ≤ 1 / ((1 − φ) + φ/p)`, where `φ` = fraction of time spent in fitness evaluation.
- Works well when fitness is **expensive**; communication overhead dominates when fitness is cheap.

**Model B — Island model (coarse-grained / distributed GA)**
The population is split into `p` islands of size `N/p`. Each island runs its own GA on its own processor. Every `M` generations, islands **migrate** individuals:

| Parameter | Symbol | Values to test |
|---|---|---|
| Migration interval | `M` | 5, 10, 25, 50 generations |
| Migration rate | `r` | 1, 2, 5 individuals (or 1–10% of the island) |
| Topology | `T` | ring, fully connected, random |
| Policy | — | send best `r`, replace worst `r` |
| Sync | — | synchronous (all islands migrate at the same generation) |

- Communication is **rare**, so it scales well even with cheap fitness.
- It changes the search: islands keep diversity and can avoid premature convergence, so quality may **improve**, not just speed.

**Model C — Evolving Fast and Slow (EFS)** (course task; Cetin & Gundogmus, arXiv:2005.05268)
Two GAs start from the **same** population of `N` and differ only in their mutation rate:

- **fast** GA: high rate `μ_fast` → long jumps, exploration
- **slow** GA: low rate `μ_slow` → short steps, exploitation

```
P ← N random individuals                         (master)
repeat until G generations are used:
    F ← GA(copy of P, μ_fast, G_in generations)  ┐ in parallel, on the "fast" and
    S ← GA(copy of P, μ_slow, G_in generations)  ┘ the "slow" machine (FastAPI)
    P ← best N of F ∪ S                          (master: one "sub-generation")
```

| Parameter | Symbol | Meaning |
|---|---|---|
| Fast mutation rate | `μ_fast` | paper: 0.9–1.0 |
| Slow mutation rate | `μ_slow` | paper: 0.1 |
| Sub-generation length | `G_in` | generations each GA runs before the master merges (not fixed in the paper) |

- Merging needs no new evaluations (every individual returns with its value) and never loses the best solution.
- Budget: both GAs together do `2 · G_in · (N − e)` evaluations per sub-generation, so EFS with `G` generations
  costs the same as a standard GA with `2G` generations and the same `N`.
- With two machines the ideal speedup is 2×.

**(Optional) Model D — Cellular GA:** individuals on a 2-D grid, each mating only with neighbours. Only if time allows.

### 2.4 Performance metrics

| Metric | Definition |
|---|---|
| Wall-clock time | `T_p` = time to finish with `p` processors |
| Speedup | `S(p) = T₁ / T_p` (T₁ = sequential GA) |
| Efficiency | `E(p) = S(p) / p` |
| Best / mean fitness | over `R` independent runs |
| Optimality gap | `gap = (f_found − f*) / f* × 100%` when the optimum `f*` is known |
| Convergence curve | best fitness vs. generation and vs. wall-clock time |
| Time-to-target | time needed to reach a given solution quality |
| Success rate | % of runs that reach the optimum or a target value |

**Fair comparison rule:** compare models with the **same total budget**, meaning the same total number of fitness evaluations (and, separately, the same wall-clock time).

---

## 3. The three optimization problems

The three problems use **three different encodings**, so the GA framework has to be generic.

### Problem 1 — Rastrigin function (continuous)

```
minimize  f(x) = 10n + Σ_{i=1}^{n} [ x_i² − 10 cos(2π x_i) ]
subject to x_i ∈ [−5.12, 5.12],  i = 1…n
optimum:  f(0,…,0) = 0
```

- **Why:** highly multimodal (many local minima). It is a standard test of whether a GA escapes local optima, which suits the island model.
- **Encoding:** real vector of length `n` (n = 30, 50, 100).
- **Operators:** SBX or BLX-α crossover, Gaussian mutation, clamping to bounds.
- **Fitness cost:** cheap → expect Model A to scale poorly. That is a useful finding.

### Problem 2 — Travelling Salesman Problem (permutation, combinatorial)

```
Given cities 1…n and distances d(i, j):
minimize  f(π) = Σ_{i=1}^{n−1} d(π_i, π_{i+1}) + d(π_n, π_1)
over all permutations π of {1, …, n}
```

- **Why:** classic NP-hard problem; known optimal tours exist for benchmarks.
- **Instances:** TSPLIB, e.g. `berlin52` (opt 7542), `kroA100` (opt 21282), `ch150` (opt 6528), plus one larger instance (e.g. `pr1002`) for scalability.
- **Encoding:** permutation.
- **Operators:** Order Crossover (OX) or PMX; swap / inversion (2-opt style) mutation.
- **Fitness cost:** O(n), grows with instance size.

### Problem 3 — 0/1 Knapsack (binary, constrained)

```
Given items i = 1…n with value v_i, weight w_i, capacity W:
maximize  f(x) = Σ v_i x_i
subject to Σ w_i x_i ≤ W,   x_i ∈ {0, 1}
```

- **Why:** a constrained problem, which shows how the GA handles infeasible solutions.
- **Instances:** generated instances (uncorrelated, weakly correlated, strongly correlated; n = 100, 500, 1000, following Pisinger's generators). The exact optimum is computed with dynamic programming for the gap.
- **Encoding:** bit string.
- **Operators:** uniform or one-point crossover, bit-flip mutation.
- **Constraint handling:** **repair** (remove items with the lowest value/weight ratio until feasible). Compare with a penalty function if time allows.

> **Optional swap:** one problem could be replaced with **University Exam Timetabling** (graph-colouring style, Toronto/Carter dataset). Check with the instructor first whether reusing work from another course project is allowed.

---

## 4. Technology stack

| Part | Choice | Reason |
|---|---|---|
| Language | Python 3.11+ | fast to develop, good libraries |
| Numerics | NumPy (+ Numba for hot fitness functions) | vectorized fitness, avoids slow pure-Python loops |
| Shared-memory parallelism | `multiprocessing` / `concurrent.futures` | multiple cores on one machine; processes avoid the GIL |
| Distributed parallelism | `mpi4py` + OpenMPI | multiple machines; island migration through `send/recv` |
| Experiments | YAML config files + a runner script | reproducible runs |
| Analysis | pandas, matplotlib, SciPy (Wilcoxon / Mann–Whitney tests) | plots + statistical significance |
| Testing | pytest | correctness of operators |

*Alternative if raw speed becomes the main goal:* C++ with OpenMP (shared memory) + MPI (distributed). This is faster but much more work. Python is the recommended choice.

---

## 5. Repository structure

```
parallel-ga/
├── README.md
├── requirements.txt
├── configs/                  # YAML experiment configs
├── data/
│   ├── tsp/                  # TSPLIB instances
│   └── knapsack/             # generated instances + known optima
├── src/pga/
│   ├── core/
│   │   ├── ga.py             # sequential GA engine
│   │   ├── operators.py      # selection, crossover, mutation (per encoding)
│   │   └── population.py
│   ├── problems/
│   │   ├── base.py           # Problem interface: encode, evaluate, random_solution
│   │   ├── rastrigin.py
│   │   ├── tsp.py
│   │   └── knapsack.py
│   ├── parallel/
│   │   ├── master_worker.py  # Model A
│   │   ├── island_mp.py      # Model B, multiprocessing (1 machine)
│   │   └── island_mpi.py     # Model B, MPI (multiple machines)
│   └── utils/                # seeding, logging, timing
├── experiments/
│   ├── run.py                # runs a config, writes results CSV
│   └── analyze.py            # tables, plots, statistical tests
├── results/                  # raw CSVs + figures
├── tests/
└── report/
```

**Key design idea:** a `Problem` interface (`random_solution()`, `evaluate(x)`, `crossover`, `mutate`). Every GA engine (sequential, master–worker, island) works with any problem, so 3 models × 3 problems takes no extra code.

---

## 6. Experimental design

**General settings**
- `R = 30` independent runs per configuration (different seeds), so the statistical tests are meaningful.
- Processor counts: `p ∈ {1, 2, 4, 8, 16}` (as far as the hardware allows).
- Same total population `N` and same total evaluation budget across models.
- Record the hardware (CPU model, cores, RAM, network) in the report.

**Experiments**

| # | Experiment | Answers |
|---|---|---|
| E1 | Tune the sequential GA on each problem (N, p_c, p_m, k) | baseline parameters |
| E2 | Master–worker speedup & efficiency vs. `p` | RQ1, RQ3 |
| E3 | Island model speedup & efficiency vs. `p` | RQ1 |
| E4 | Quality: sequential vs. master–worker vs. island (same budget) | RQ2 |
| E5 | Island parameter study: `M`, `r`, topology | RQ4 |
| E6 | Effect of fitness cost: vary problem size (n) or add artificial delay | RQ3 |
| E7 | *(optional)* Multi-machine MPI run vs. single machine | scalability |

**Outputs:** speedup/efficiency plots, convergence curves, box plots of final fitness, a results table (mean ± std, best, gap), and Wilcoxon tests (α = 0.05).

---

## 7. Step-by-step roadmap

### Phase 0 — Setup
- [x] Create the GitHub repo, folder structure, `requirements.txt`, virtual env
- [ ] Install OpenMPI + mpi4py and check with a "hello world" MPI script *(deferred; course uses FastAPI for multi-machine. Do not block on MPI.)*
- [x] Download TSPLIB instances; write the knapsack instance generator + DP solver for optima

### Phase 1 — Sequential GA (the foundation)
- [x] `Problem` interface + Rastrigin, TSP, Knapsack implementations
- [x] Operators for real, permutation and binary encodings
- [x] Sequential GA engine with elitism, seeding and logging per generation
- [x] Unit tests: permutation operators keep valid permutations, knapsack repair is always feasible, etc.
- [x] Sanity check: GA reaches near-optimal values on small instances (berlin52, Rastrigin n=10)

### Phase 2 — Master–worker model (Model A) *(person 2)*
- [x] Parallel fitness evaluation with a process pool (batching individuals into chunks) → `ProcessPoolEvaluator`
- [x] FastAPI coordinator + workers so fitness batches can run on other processes/machines (course) → `http_worker.py` + `HttpEvaluator`
- [x] Verify: same seed → same result as the sequential GA (tests for both backends, all 3 problems)
- [x] Measure time split (fitness vs. GA operators vs. communication) to estimate `φ` → `result.timings`
- [x] Expensive-fitness option (`eval_cost_ms`) + quick speedup benchmark (`bench_master_worker.py`)

### Phase 3 — Island model (Model B)
- [x] Island model with `multiprocessing` (one process per island, queues for migration)
- [x] Configurable topology, interval, rate, policy
- [ ] MPI version (`island_mpi.py`) for multiple machines *(stub only; do not block on OpenMPI)*
- [x] Verify: with `M = ∞` (no migration) islands behave as independent GAs

### Phase 4 — Experiment framework
- [x] YAML configs + `run.py` that writes one CSV row per run (`--output`)
- [x] Batch scripts for all experiments (E1–E6) → `experiments/run_batch.py` + `configs/batch_smoke.yaml` (short seeds; not overnight)
- [x] `analyze.py`: plots, tables, statistical tests (Mann–Whitney if SciPy is installed)

### Phase 5 — Run experiments
- [x] Campaign runner + one spec per experiment → `experiments/campaign.py`, `configs/experiments/`
- [x] Island fixes before measuring: full topology takes only `r` immigrants, process version reproducible, start-up time excluded
- [x] E1 tuning → fix parameters (`results/E1_*_summary.csv`)
- [x] E4, E5 quality runs (any machine)
- [x] E2, E3, E6 timing runs (on the machine you report: Apple Silicon, 10 cores)
- [x] E4b: E4 again with the islands given the **same number of evaluations** as the sequential GA
  (each island keeps its own elites unevaluated, so with equal generations 8 islands did 22% fewer evaluations)
- [ ] E7 on multiple machines if available (lab PCs / cloud VMs) — optional

### Phase 6 — Analysis & report
- [x] Figures, tables and statistical tests from the campaign CSVs → `experiments/analyze_campaign.py` → `results/report/`
- [x] Speedups reported per evaluation (fair when models do different amounts of work)
- [ ] Interpret results against RQ1–RQ4
- [ ] Discuss Amdahl's law, communication overhead, and when the island model helps or hurts quality
- [ ] Write the report: intro, background, method, implementation, experiments, results, discussion, conclusion
- [ ] Prepare presentation slides + a short demo

### Phase 6b — Evolving Fast and Slow (course tasks 1, 2, 4)
- [x] EFS algorithm: fast + slow GA from the same population, merge to the best `N` every `G_in` generations → `src/pga/parallel/efs.py`
- [x] Backends: one process, two local processes, two FastAPI workers ("fast" + "slow" machine, `/efs/evolve`) — same result on all (tested)
- [x] `model: efs` in `run.py`; experiment specs E8 (tuning) + generator for E9/E10 (`experiments/make_efs_specs.py`)
- [x] Figures and tables for E8–E10 in `analyze_campaign.py` (islands from E4b as the bonus comparison)
- [ ] Run E8 → `make_efs_specs.py` → E9, E10 (on the machine you report)
- [ ] Interpret EFS vs standard GA vs islands (RQ5)

### Phase 7 — Final polish
- [ ] Clean code, docstrings, final README with "how to run"
- [ ] Make sure every figure in the report can be regenerated with one command

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Master–worker shows no speedup (fitness too cheap) | Expected and worth discussing; show it with E6 by increasing fitness cost |
| Python too slow | Vectorize with NumPy, JIT with Numba; keep the GA logic simple |
| MPI setup problems on multiple machines | Do everything with `multiprocessing` first; MPI is an extension |
| Too many experiment combinations | Run the full parameter study (E5) on one problem only |
| Non-reproducible results | Fixed seeds per run and per island; log all configs |

---

## 9. How to run

Python 3.11+ (tested on 3.13 and 3.14). From the repo root:

```bash
python3 -m venv .venv          # if this fails on Homebrew: uv venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# unit + sanity + master–worker + island tests
pytest
```

### Phase 1 — sequential GA

```bash
python experiments/run.py --config configs/rastrigin_seq.yaml
python experiments/run.py --config configs/tsp_berlin52_seq.yaml
python experiments/run.py --config configs/knapsack_seq.yaml

# regenerate small knapsack JSON instances
python -c "from pathlib import Path; from pga.problems.knapsack import write_sample_instances; write_sample_instances(Path('data/knapsack'))"
```

### Phase 2 — master–worker (Model A)

**Local processes** (`parallel.backend: process`):

```bash
python experiments/run.py --config configs/tsp_berlin52_mw.yaml               # cheap fitness
python experiments/run.py --config configs/rastrigin_mw_costly.yaml --workers 4  # +2 ms per evaluation
```

**FastAPI workers** (`parallel.backend: http`). Start the workers in one terminal, run the GA in another:

```bash
python experiments/launch_workers.py --n 2          # workers on http://127.0.0.1:8001, :8002
python experiments/run.py --config configs/rastrigin_mw_http.yaml
```

Other machines: on each machine run `python -m pga.parallel.http_worker --host 0.0.0.0 --port 8001`
(or `launch_workers.py --host 0.0.0.0`), then put `http://<machine-ip>:<port>` in `parallel.worker_urls`.
Every machine needs this repo and the same `data/` files.

**Speedup check** (sequential T₁ vs. master–worker for each p, plus the Amdahl bound):

```bash
python experiments/bench_master_worker.py --config configs/rastrigin_mw_costly.yaml --workers 1 2 4
```

**Config keys added in Phase 2**

| Key | Meaning |
|---|---|
| `model: master_worker` | use Model A instead of `sequential` |
| `parallel.backend` | `process` (one machine) or `http` (FastAPI workers) |
| `parallel.workers` | number of worker processes (`process` backend); `--workers` overrides it |
| `parallel.chunks_per_worker` | > 1 = smaller chunks, better load balance, more messages |
| `parallel.worker_urls` | list of worker URLs (`http` backend) |
| `problem_params.eval_cost_ms` | add a fixed CPU cost per evaluation (README §6, E6) |

`run.py` now prints a `timings` block: `breed_seconds` (selection, crossover, mutation on the master),
`eval_wall_seconds` (master waiting for fitness), `eval_overhead_seconds` (communication), and `phi`.

### Phase 3 — island model (Model B)

One process per island. `ga.population_size` is the **total** `N`; each island has size `N/p`.
Synchronous migration every `M` generations: send best `r`, replace worst `r`.
`migration_interval: inf` (or `null`) disables migration.

```bash
python experiments/run.py --config configs/rastrigin_island.yaml
python experiments/run.py --config configs/rastrigin_island_no_migrate.yaml
python experiments/run.py --config configs/tsp_island.yaml
```

| Key | Meaning |
|---|---|
| `model: island` | Model B |
| `island.n_islands` | `p` |
| `island.migration_interval` | `M` (`inf` / `null` = no migration) |
| `island.migration_rate` | `r` individuals |
| `island.topology` | `ring`, `fully_connected`, or `random` |
| `island.policy` | `best_replace_worst` (each island keeps the best `r` arrivals and replaces its worst `r`) |
| `parallel.backend` | `process` (default, one process per island) or `serial` (same result, one process; for quality-only runs) |

### Phase 4 — CSV + analyse (not overnight E1–E6)

```bash
python experiments/run.py --config configs/rastrigin_island.yaml --output results/runs.csv
python experiments/run_batch.py --batch configs/batch_smoke.yaml --output results/runs.csv
python experiments/analyze.py --results results/runs.csv --plot results/models.png
```

For the full E1–E7 campaign use `experiments/campaign.py` (Phase 5 below). Island MPI is optional.

### Phase 5 — experiment campaign (E1–E7)

Each experiment is a spec in `configs/experiments/` (base config + seeds + the parameters to vary).
`campaign.py` runs every combination × every seed and appends one row per run to
`results/<experiment>.csv`, then writes `results/<experiment>_summary.csv` (mean ± std, median, best, gap, time).
It is **resumable**: stop with Ctrl+C, run the same command again, finished runs are skipped.

```bash
python experiments/campaign.py --list configs/experiments/E*.yaml     # how many runs each one has
python experiments/campaign.py --quick configs/experiments/E3_island_speedup.yaml   # 2-minute check

# quality experiments: any machine, can run at the same time as each other
python experiments/campaign.py configs/experiments/E1_*.yaml
python experiments/campaign.py configs/experiments/E4_quality.yaml
python experiments/campaign.py configs/experiments/E5_island_params.yaml configs/experiments/E5b_no_migration.yaml

# timing experiments: on the machine you report, with nothing else running
python experiments/campaign.py configs/experiments/E2_master_worker_speedup.yaml \
    configs/experiments/E3_island_speedup.yaml configs/experiments/E6_fitness_cost.yaml
```

| Experiment | Question | Where | Runs |
|---|---|---|---|
| E1 `E1_tuning_*` | best N, p_m, k per problem (fixed budget 48,000 evaluations) | any | 3 × 270 |
| E2 `E2_master_worker_speedup` | master–worker speedup, p = 1, 2, 4, 8 | your machine, alone | 60 |
| E3 `E3_island_speedup` | island speedup, p = 1, 2, 4, 8 | your machine, alone | 75 |
| E4 `E4_quality` | sequential vs 4 / 8 islands, 30 seeds (same generations) | any | 270 |
| E4b `E4b_quality_equal_budget` | same, islands given the same number of evaluations | any | 180 |
| E5 `E5_island_params` (+ `E5b`) | M × r × topology on Rastrigin | any | 360 + 10 |
| E6 `E6_fitness_cost` | which model wins as fitness gets expensive | your machine, alone | 36 |
| E7 `E7_multi_machine` | FastAPI workers on several machines (optional, edit URLs) | several machines | 6 |
| E8 `E8_efs_tuning_*` | EFS: fast rate × slow rate × `G_in` per problem | any | 3 × 120 |
| E9 `E9_efs_quality` (generated) | EFS vs standard GA, GA with only the slow / only the fast rate, half-budget GA; 30 seeds | any | 450 |
| E10 `E10_efs_speed` (generated) | EFS on 1 process / 2 processes / 2 FastAPI workers vs standard GA | your machine, alone + 2 workers | 48 |

### Evolving Fast and Slow (E8 → E9, E10)

```bash
# 1. tune EFS (quality only; the three can run at the same time in three terminals)
python experiments/campaign.py configs/experiments/E8_efs_tuning_tsp.yaml
python experiments/campaign.py configs/experiments/E8_efs_tuning_rastrigin.yaml
python experiments/campaign.py configs/experiments/E8_efs_tuning_knapsack.yaml

# 2. write E9 and E10 from the best E8 settings
python experiments/make_efs_specs.py

# 3. accuracy: EFS vs standard GAs (quality only)
python experiments/campaign.py configs/experiments/E9_efs_quality.yaml

# 4. speed (timing: nothing else running). First start the fast and slow workers in another terminal:
python experiments/launch_workers.py --n 2          # fast = :8001, slow = :8002
python experiments/campaign.py configs/experiments/E10_efs_speed.yaml
```

Run one EFS config by hand:

```bash
python experiments/run.py --config configs/rastrigin_efs.yaml
```

| Key | Meaning |
|---|---|
| `model: efs` | Evolving Fast and Slow |
| `ga.generations` | generations **each** of the two GAs runs (half of a standard GA's for the same evaluations) |
| `ga.mutation_prob` | not used: each GA has its own rate below |
| `efs.fast_mutation` / `efs.slow_mutation` | `μ_fast` / `μ_slow` |
| `efs.sub_generations` | `G_in`, generations between two merges |
| `parallel.backend` | `serial` (one process), `process` (two local processes) or `http` (two FastAPI workers) |
| `parallel.fast_url` / `parallel.slow_url` | the two workers for `http` (start them with `launch_workers.py` or on other machines with `--host 0.0.0.0`) |

### Phase 6 — figures, tables, statistics

```bash
python experiments/analyze_campaign.py          # reads results/E*.csv, writes results/report/
```

Writes `fig1_master_worker_speedup`, `fig2_island_speedup`, `fig3_quality`, `fig4_island_params`,
`fig5_fitness_cost`, `fig6_efs_quality`, `fig7_efs_speed` (PNG + PDF) and `tables.md` (all tables, Mann–Whitney U + Holm, A12 effect sizes,
Kruskal–Wallis for E5), plus one CSV per table.

Tuned settings (from E1, used by E2–E6): N = 64, G = 750, crossover 0.9, elitism 2;
TSP p_m = 0.8, k = 5; Rastrigin (n = 30) p_m = 0.01, k = 2; knapsack (n = 500, strongly correlated) N = 128, G = 375, p_m = 0.002, k = 2.

---

## 10. References (starting points)

- E. Cantú-Paz, *Efficient and Accurate Parallel Genetic Algorithms*, Kluwer, 2000.
- E. Alba & M. Tomassini, "Parallelism and evolutionary algorithms," *IEEE Trans. Evolutionary Computation*, 6(5), 2002.
- D. E. Goldberg, *Genetic Algorithms in Search, Optimization and Machine Learning*, 1989.
- G. Reinelt, "TSPLIB — A traveling salesman problem library," *ORSA J. Computing*, 1991.
- D. Pisinger, "Where are the hard knapsack problems?", *Computers & Operations Research*, 2005.
- U. Cetin & Y. E. Gundogmus, "Feature Selection with Evolving, Fast and Slow Using Two Parallel Genetic Algorithms," arXiv:2005.05268. (course Project 2 — implemented as Model C, `src/pga/parallel/efs.py`.)