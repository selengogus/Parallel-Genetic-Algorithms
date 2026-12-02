"""Wall-clock timing for later speedup / efficiency tables (README §2.4)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Timer:
    """Simple monotonic timer. ``elapsed`` is seconds since ``start()``."""

    _t0: float | None = field(default=None, repr=False)

    def start(self) -> Timer:
        self._t0 = time.perf_counter()
        return self

    @property
    def elapsed(self) -> float:
        if self._t0 is None:
            raise RuntimeError("Timer.start() was not called")
        return time.perf_counter() - self._t0
