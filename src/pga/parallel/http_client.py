"""Master side of the FastAPI master–worker (Model A over HTTP).

``HttpEvaluator`` sends one chunk to each worker URL **at the same time**
(one thread per worker, since the master is only waiting on the network),
then merges the answers back in the original order.
"""

from __future__ import annotations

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
        # Keep-alive connections: one TCP connection per worker for the whole run.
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
        if len(ids) != 1:  # pragma: no cover - same code everywhere ⇒ same id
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
