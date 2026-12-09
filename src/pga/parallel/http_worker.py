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


class EFSEvolveRequest(BaseModel):
    problem_id: str
    chromosomes: list[list[float]]
    objectives: list[float]
    ga: dict  # GAConfig fields
    generations: int
    seed: int


class EFSEvolveResponse(BaseModel):
    chromosomes: list[list[float]]
    objectives: list[float]
    n_evaluations: int
    compute_seconds: float


def problem_id_for(kind: str, params: dict) -> str:
    """same config so same id on every worker."""
    blob = json.dumps({"problem": kind.lower(), "params": params}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def _to_array(rows: list[list[float]], problem: Problem) -> np.ndarray:
    """JSON numbers to NumPy"""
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

    @app.post("/efs/evolve", response_model=EFSEvolveResponse)
    def efs_evolve(req: EFSEvolveRequest) -> EFSEvolveResponse:
        """run a few GA generations from the masters population"""
        from pga.core.ga import GAConfig
        from pga.parallel.efs import evolve_from, population_from_arrays

        problem = problems.get(req.problem_id)
        if problem is None:
            raise HTTPException(status_code=404, detail="unknown problem_id; call /setup first")
        if len(req.chromosomes) != len(req.objectives) or not req.chromosomes:
            raise HTTPException(status_code=422, detail="chromosomes and objectives must be non-empty and the same length")
        try:
            cfg = GAConfig(**req.ga)
            cfg.validate()
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        pop = population_from_arrays(problem, req.chromosomes, req.objectives)
        out, n_eval, seconds = evolve_from(problem, pop, cfg, req.generations, req.seed)
        return EFSEvolveResponse(
            chromosomes=[c.tolist() for c in out.chromosomes],
            objectives=[float(v) for v in out.objectives],
            n_evaluations=n_eval,
            compute_seconds=seconds,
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
