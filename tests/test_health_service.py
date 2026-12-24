"""Test structured readiness using the same SQLAlchemy engine interface."""

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine

from calorie_diary.schemas.health import HealthResponse
from calorie_diary.services.health import check_health


@pytest.mark.parametrize("inference_ready", [True, False])
@pytest.mark.parametrize("database_ready", [True, False])
def test_readiness_combinations(
    inference_ready: bool,
    database_ready: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Always ping the database and calculate readiness from both flags."""
    engine = create_engine("sqlite://")
    calls = 0

    def ping(candidate: object) -> bool:
        nonlocal calls
        assert candidate is engine
        calls += 1
        return database_ready

    monkeypatch.setattr("calorie_diary.services.health.ping_database", ping)
    try:
        result = check_health(engine=engine, inference_ready=inference_ready)
        assert result.status == (
            "ready" if inference_ready and database_ready else "not_ready"
        )
        assert result.inference_ready is inference_ready
        assert result.database_ready is database_ready
        assert calls == 1
    finally:
        engine.dispose()


def test_live_database_ping_uses_existing_engine() -> None:
    """Exercise the existing ping helper against an in-memory database."""
    engine = create_engine("sqlite://")
    try:
        assert check_health(engine=engine, inference_ready=True).status == "ready"
    finally:
        engine.dispose()


def test_invalid_readiness_schema() -> None:
    """Reject an inconsistent overall status."""
    with pytest.raises(ValidationError):
        HealthResponse(status="ready", inference_ready=True, database_ready=False)

    with pytest.raises(ValidationError):
        HealthResponse(status="not_ready", inference_ready=True, database_ready=True)
