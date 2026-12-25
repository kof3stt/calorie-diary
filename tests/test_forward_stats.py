"""Test bounded statistics and validation independently of FastAPI."""

from concurrent.futures import ThreadPoolExecutor
from math import inf, nan

import pytest

from calorie_diary.services.stats import WINDOW_SIZE, ForwardStats


def test_empty_snapshot() -> None:
    """Empty counters and quantiles follow the API contract."""
    result = ForwardStats().snapshot()
    assert result.model_dump() == {
        "request_count": 0,
        "error_count": 0,
        "p50_ms": None,
        "p95_ms": None,
    }


def test_linear_quantiles_and_error_count() -> None:
    """Include both successful and failed requests in latency quantiles."""
    stats = ForwardStats()
    for code, ms in [(200, 10), (401, 20), (200, 30), (422, 40), (503, 100)]:
        stats.record(status_code=code, elapsed_ms=ms)
    result = stats.snapshot()
    assert result.request_count == 5
    assert result.error_count == 3
    assert result.p50_ms == pytest.approx(30)
    assert result.p95_ms == pytest.approx(88)


def test_window_is_bounded_but_counts_are_not() -> None:
    """Evict old durations without erasing lifetime errors."""
    stats = ForwardStats()
    stats.record(status_code=503, elapsed_ms=99999)
    for value in range(1, WINDOW_SIZE + 1):
        stats.record(status_code=200, elapsed_ms=value)
    result = stats.snapshot()
    assert result.request_count == WINDOW_SIZE + 1
    assert result.error_count == 1
    assert result.p50_ms == pytest.approx(250.5)
    assert result.p95_ms == pytest.approx(475.05)


@pytest.mark.parametrize("code", [199, 600, -1])
def test_invalid_status_does_not_mutate(code: int) -> None:
    """Reject non-final status codes before mutating any state."""
    stats = ForwardStats()
    with pytest.raises(ValueError):
        stats.record(status_code=code, elapsed_ms=1)
    assert stats.snapshot().request_count == 0


@pytest.mark.parametrize("duration", [-0.1, nan, inf, -inf])
def test_invalid_duration_does_not_mutate(duration: float) -> None:
    """Reject negative and nonfinite durations."""
    stats = ForwardStats()
    with pytest.raises(ValueError):
        stats.record(status_code=200, elapsed_ms=duration)
    assert stats.snapshot().request_count == 0


@pytest.mark.parametrize("code", [200, 399, 400, 599])
def test_one_measurement_and_status_boundaries(code: int) -> None:
    """Include 3xx in count, 4xx/5xx in errors, and allow zero duration."""
    stats = ForwardStats()
    stats.record(status_code=code, elapsed_ms=0)
    result = stats.snapshot()
    assert result.request_count == 1
    assert result.error_count == int(code >= 400)
    assert result.p50_ms == result.p95_ms == 0


def test_concurrent_updates() -> None:
    """Concurrent calls preserve all lifetime counts and a coherent window."""
    stats = ForwardStats()

    def record(index: int) -> None:
        stats.record(status_code=503 if index % 2 else 200, elapsed_ms=2.0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(record, range(1000)))

    result = stats.snapshot()
    assert result.request_count == 1000
    assert result.error_count == 500
    assert result.p50_ms == result.p95_ms == 2.0
