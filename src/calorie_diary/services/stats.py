"""Collect process-wide statistics for completed forward requests."""

from collections import deque
from math import isfinite
from threading import Lock
from typing import Final

import numpy as np

from calorie_diary.schemas.stats import ServiceStatsResponse

WINDOW_SIZE: Final[int] = 500


class ForwardStats:
    """Maintain lifetime request counts and a bounded latency window."""

    def __init__(self) -> None:
        """Initialize an empty thread-safe statistics collector."""
        self._lock = Lock()
        self._times: deque[float] = deque(maxlen=WINDOW_SIZE)
        self._count = 0
        self._errors = 0

    def record(self, *, status_code: int, elapsed_ms: float) -> None:
        """Record the final status and elapsed time of one completed request.

        Args:
            status_code: Final HTTP response status (200 through 599).
            elapsed_ms: Finite, non-negative duration in milliseconds.

        Raises:
            ValueError: If the status or duration is invalid.
        """
        if not 200 <= status_code <= 599:
            raise ValueError("Invalid final status")
        if not isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError("Invalid duration")

        with self._lock:
            self._times.append(elapsed_ms)
            self._count += 1
            if status_code >= 400:
                self._errors += 1

    def snapshot(self) -> ServiceStatsResponse:
        """Return a consistent snapshot without holding the lock for quantiles.

        Returns:
            Lifetime counters and the linear p50/p95 of up to 500 durations.
        """
        with self._lock:
            count, errors = self._count, self._errors
            times = tuple(self._times)

        p50: float | None = None
        p95: float | None = None
        if times:
            quantiles = np.quantile(times, [0.50, 0.95], method="linear")
            p50, p95 = float(quantiles[0]), float(quantiles[1])

        return ServiceStatsResponse(
            request_count=count,
            error_count=errors,
            p50_ms=p50,
            p95_ms=p95,
        )
