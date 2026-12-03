"""FastAPI fitness worker (Model A over the network, course requirement).

A worker is a small web server that only knows how to compute f(x).
Start one per CPU core, on any machine that has this repo installed:

    python -m pga.parallel.http_worker --port 8001
    python -m pga.parallel.http_worker --host 0.0.0.0 --port 8001   # reachable from other machines

Endpoints
---------
GET  /health    → {"status": "ok", "problems": [...]}
POST /setup     {"problem": "tsp", "params": {...}}            → {"problem_id", "name", "dimension", "encoding"}
POST /evaluate  {"problem_id": "...", "chromosomes": [[...]]}  → {"objectives": [...], "compute_seconds": t}

``/setup`` is called once per run: the worker builds the problem from the same
config the master uses (via ``pga.problems.registry``) and caches it, so later
``/evaluate`` calls only carry chromosomes, not the whole problem.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pga.problems.base import Encoding, Problem
from pga.problems.registry import build_problem


class SetupRequest(BaseModel):
    problem: str
    params: dict = Field(default_factory=dict)


class SetupResponse(BaseModel):
    problem_id: str
    name: str
    dimension: int
    encoding: str


class EvaluateRequest(BaseModel):
    problem_id: str
    chromosomes: list[list[float]]


class EvaluateResponse(BaseModel):
    objectives: list[float]
    compute_seconds: float


def problem_id_for(kind: str, params: dict) -> str:
    """Same config ⇒ same id, on every worker."""
    blob = json.dumps({"problem": kind.lower(), "params": params}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def _to_array(rows: list[list[float]], problem: Problem) -> np.ndarray:
    """JSON numbers → NumPy with the right dtype (ints for permutation / binary)."""
    X = np.asarray(rows, dtype=float)
    if problem.encoding is Encoding.REAL:
        return X
    return np.rint(X).astype(np.int64)


def create_app() -> FastAPI:
    app = FastAPI(title="PGA fitness worker")
    problems: dict[str, Problem] = {}

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "problems": sorted(problems)}

    @app.post("/setup", response_model=SetupResponse)
    def setup(req: SetupRequest) -> SetupResponse:
        pid = problem_id_for(req.problem, req.params)
        if pid not in problems:
            try:
                problems[pid] = build_problem(req.problem, req.params)
            except (ValueError, FileNotFoundError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        p = problems[pid]
        return SetupResponse(problem_id=pid, name=p.name, dimension=p.dimension, encoding=p.encoding.value)

    # Plain ``def`` (not ``async``): FastAPI runs it in a thread, so a long
    # evaluation does not block /health. One worker process ≈ one CPU core.
    @app.post("/evaluate", response_model=EvaluateResponse)
    def evaluate(req: EvaluateRequest) -> EvaluateResponse:
        problem = problems.get(req.problem_id)
        if problem is None:
            raise HTTPException(status_code=404, detail="unknown problem_id; call /setup first")
        X = _to_array(req.chromosomes, problem)
        if X.ndim != 2 or X.shape[1] != problem.dimension:
            raise HTTPException(status_code=422, detail=f"expected rows of length {problem.dimension}")
        t0 = time.perf_counter()
        objectives = problem.evaluate_many(list(X))
        return EvaluateResponse(
            objectives=[float(v) for v in objectives],
            compute_seconds=time.perf_counter() - t0,
        )

    return app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="Start one FastAPI fitness worker.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args(argv)
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
