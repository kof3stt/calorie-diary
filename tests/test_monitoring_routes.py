"""Test monitoring routers in an isolated app before shared integration."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from calorie_diary.api.dependencies import get_current_user_id
from calorie_diary.api.middleware.stats import ForwardStatsMiddleware
from calorie_diary.api.routes import health, stats
from calorie_diary.services.stats import ForwardStats


@pytest.fixture
def app() -> FastAPI:
    """Create a minimal test app and attach real monitoring components."""
    app = FastAPI()
    app.state.forward_stats = ForwardStats()
    app.state.model_state = SimpleNamespace(
        model_name="CNN", num_classes=123, inference_ready=True
    )
    app.state.engine = create_engine("sqlite://")
    app.include_router(health.router)
    app.include_router(stats.router)
    app.add_middleware(ForwardStatsMiddleware)

    @app.post("/forward")
    def forward() -> dict[str, bool]:
        return {"ok": True}

    return app


def test_stats_requires_jwt(app: FastAPI) -> None:
    """Unauthenticated access is rejected by the existing JWT dependency."""
    with TestClient(app) as client:
        assert client.get("/stats").status_code == 401


def test_stats_uses_lifetime_collector(app: FastAPI) -> None:
    """An authenticated user reads aggregate data, not a per-user filter."""
    app.dependency_overrides[get_current_user_id] = lambda: 1
    with TestClient(app) as client:
        assert client.post("/forward").status_code == 200
        first = client.get("/stats")
        assert first.status_code == 200
        assert first.headers["Cache-Control"] == "no-store"
        assert first.json()["request_count"] == 1
        assert first.json()["error_count"] == 0
        assert first.json()["p50_ms"] >= 0
        assert client.get("/stats").json() == first.json()


@pytest.mark.parametrize("model_ready", [True, False])
@pytest.mark.parametrize("db_ready", [True, False])
def test_health_http_response(
    app: FastAPI,
    model_ready: bool,
    db_ready: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Health is public and reports both flags with the correct HTTP status."""
    app.state.model_state.inference_ready = model_ready

    def ping(engine: object) -> bool:
        return db_ready

    monkeypatch.setattr("calorie_diary.services.health.ping_database", ping)
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == (200 if model_ready and db_ready else 503)
        assert response.headers["Cache-Control"] == "no-store"
        assert response.json() == {
            "status": "ready" if model_ready and db_ready else "not_ready",
            "inference_ready": model_ready,
            "database_ready": db_ready,
        }
        assert app.state.forward_stats.snapshot().request_count == 0
