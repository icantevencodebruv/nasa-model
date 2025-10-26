"""Timing utilities for latency measurement."""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Iterator


@dataclass
class TimerResult:
    """Simple structure for elapsed time measurements."""

    seconds: float


@contextlib.contextmanager
def timer() -> Iterator[TimerResult]:
    """Context manager that measures elapsed wall-clock time."""
    start = time.perf_counter()
    result = TimerResult(seconds=0.0)
    try:
        yield result
    finally:
        result.seconds = time.perf_counter() - start
