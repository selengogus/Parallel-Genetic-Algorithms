#!/usr/bin/env python3
"""Start N FastAPI fitness workers on consecutive ports (one process each).

    python experiments/launch_workers.py --n 4                 # ports 8001-8004, localhost
    python experiments/launch_workers.py --n 4 --host 0.0.0.0  # reachable from other machines

Prints the worker URLs to paste into a config's ``parallel.worker_urls``.
Ctrl+C stops all workers.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def wait_healthy(url: str, timeout: float = 20.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            if httpx.get(f"{url}/health", timeout=1.0).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=os.cpu_count() or 2, help="number of workers")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--base-port", type=int, default=8001)
    args = parser.parse_args(argv)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    procs = []
    urls = []
    for i in range(args.n):
        port = args.base_port + i
        procs.append(
            subprocess.Popen(
                [sys.executable, "-m", "pga.parallel.http_worker", "--host", args.host, "--port", str(port)],
                env=env,
            )
        )
        host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        urls.append(f"http://{host}:{port}")

    try:
        for u in urls:
            if not wait_healthy(u):
                raise SystemExit(f"worker {u} did not start")
        print("workers ready:")
        for u in urls:
            print(f"  - {u}")
        print("Ctrl+C to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
