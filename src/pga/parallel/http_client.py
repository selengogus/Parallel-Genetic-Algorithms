from __future__ import annotations

import dataclasses
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import httpx
import numpy as np

from pga.core.evaluation import EvalStats, split_chunks


class HttpEvaluator:
    def __init__(
        self,
        problem_kind: str,
        problem_params: dict | None,
        worker_urls: Sequence[str],
        *,
        timeout: float = 120.0,
    ) -> None:
        if not worker_urls:
            raise ValueError("need at least one worker URL")
        self.worker_urls = list(worker_urls)
        self._clients = [httpx.Client(base_url=u, timeout=timeout) for u in self.worker_urls]
        self._threads = ThreadPoolExecutor(max_workers=len(self._clients))
        self.stats = EvalStats()
        self.problem_id = self._setup(problem_kind, dict(problem_params or {}))

    def _setup(self, kind: str, params: dict) -> str:
        ids = set()
        for client in self._clients:
            r = client.post("/setup", json={"problem": kind, "params": params})
            if r.status_code != 200:
                raise RuntimeError(f"{client.base_url} /setup failed: {r.status_code} {r.text}")
            ids.add(r.json()["problem_id"])
        if len(ids) != 1:
            raise RuntimeError(f"workers disagree on problem id: {ids}")
        return ids.pop()

    def _post_chunk(self, client: httpx.Client, rows: list) -> tuple[np.ndarray, float]:
        r = client.post("/evaluate", json={"problem_id": self.problem_id, "chromosomes": rows})
        r.raise_for_status()
        data = r.json()
        return np.asarray(data["objectives"], dtype=float), float(data["compute_seconds"])

    def evaluate(self, chromosomes: Sequence[np.ndarray]) -> np.ndarray:
        n = len(chromosomes)
        if n == 0:
            return np.empty(0)
        t0 = time.perf_counter()
        X = np.stack([np.asarray(c) for c in chromosomes])
        slices = split_chunks(n, len(self._clients))
        futures = [
            self._threads.submit(self._post_chunk, client, X[s].tolist())
            for client, s in zip(self._clients, slices)
        ]
        results = [f.result() for f in futures]
        objectives = np.concatenate([obj for obj, _ in results])
        self.stats.add(n, time.perf_counter() - t0, [dt for _, dt in results])
        return objectives

    def close(self) -> None:
        self._threads.shutdown(wait=True)
        for c in self._clients:
            c.close()

    def __enter__(self) -> HttpEvaluator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class HttpFastSlowPair:
    """EFS over FastAPI: high-mutation GA (fast_url) and low-mutation GA (slow_url) at the same time"""

    def __init__(
        self,
        problem,
        problem_kind: str,
        problem_params: dict | None,
        fast_url: str,
        slow_url: str,
        *,
        timeout: float = 600.0,
    ) -> None:
        from pga.parallel.efs import SideResult, population_from_arrays

        self._side_result = SideResult
        self._to_population = population_from_arrays
        self.problem = problem
        self.urls = {"fast": fast_url, "slow": slow_url}
        self._clients = {role: httpx.Client(base_url=url, timeout=timeout) for role, url in self.urls.items()}
        self._threads = ThreadPoolExecutor(max_workers=2)
        ids = set()
        for role, client in self._clients.items():
            r = client.post("/setup", json={"problem": problem_kind, "params": dict(problem_params or {})})
            if r.status_code != 200:
                raise RuntimeError(f"{role} worker {self.urls[role]} /setup failed: {r.status_code} {r.text}")
            ids.add(r.json()["problem_id"])
        if len(ids) != 1:
            raise RuntimeError(f"fast and slow workers disagree on problem id: {ids}")
        self.problem_id = ids.pop()

    def _call(self, role: str, rows: list, objectives: list, cfg, generations: int, seed: int):
        body = {
            "problem_id": self.problem_id,
            "chromosomes": rows,
            "objectives": objectives,
            "ga": dataclasses.asdict(cfg),
            "generations": int(generations),
            "seed": int(seed),
        }
        r = self._clients[role].post("/efs/evolve", json=body)
        if r.status_code != 200:
            raise RuntimeError(f"{role} worker {self.urls[role]}: {r.status_code} {r.text}")
        data = r.json()
        pop = self._to_population(self.problem, data["chromosomes"], data["objectives"])
        return self._side_result(pop, int(data["n_evaluations"]), float(data["compute_seconds"]))

    def run(self, population, fast_cfg, slow_cfg, generations, fast_seed, slow_seed):
        rows = [np.asarray(c).tolist() for c in population.chromosomes]
        objs = [float(o) for o in population.objectives]
        futures = [
            self._threads.submit(self._call, "fast", rows, objs, fast_cfg, generations, fast_seed),
            self._threads.submit(self._call, "slow", rows, objs, slow_cfg, generations, slow_seed),
        ]
        return futures[0].result(), futures[1].result()

    def close(self) -> None:
        self._threads.shutdown(wait=True)
        for c in self._clients.values():
            c.close()


def run_efs_http(problem, problem_kind: str, problem_params: dict | None, config, efs, fast_url: str, slow_url: str):
    """EFS with the fast GA on fast_url and the slow GA on slow_url."""
    from pga.parallel.efs import run_efs

    efs.validate(config)
    pair = HttpFastSlowPair(problem, problem_kind, problem_params, fast_url, slow_url)
    try:
        return run_efs(problem, config, efs, pair)
    finally:
        pair.close()
