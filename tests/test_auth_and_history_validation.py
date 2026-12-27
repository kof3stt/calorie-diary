"""Exercise security and request validation on the production routers."""

from time import time
from unittest.mock import MagicMock, patch

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from calorie_diary.api.dependencies import get_session
from calorie_diary.api.routes import auth, history, stats
from calorie_diary.core.config import get_settings
from calorie_diary.core.constants import JWT_ALGORITHM
from calorie_diary.core.security import create_access_token, decode_access_token
from calorie_diary.services.stats import ForwardStats


@pytest.fixture
def api() -> FastAPI:
    """Use the real routers with an isolated mock session, never a live database."""
    app = FastAPI()
    app.include_router(auth.router)
    app.include_router(history.router)
    app.include_router(stats.router)
    app.state.forward_stats = ForwardStats()
    app.dependency_overrides[get_session] = lambda: MagicMock()
    return app


def _bearer() -> dict[str, str]:
    token = create_access_token(user_id=42, settings=get_settings().jwt)
    return {"Authorization": f"Bearer {token}"}


def test_issue_token_and_validate_claims(api: FastAPI) -> None:
    """Require the bot key and return a JWT containing the stored user's ID."""
    settings = get_settings()
    profile = {"telegram_id": 123456, "first_name": "Test user"}
    key = {"X-Bot-API-Key": settings.bot.api_key.get_secret_value()}
    with (
        TestClient(api) as client,
        patch("calorie_diary.api.routes.auth.UserRepository") as repository,
    ):
        repository.return_value.upsert_from_telegram.return_value.id = 42
        assert client.post("/auth/token", json=profile).status_code == 401
        repository.assert_not_called()
        response = client.post("/auth/token", json=profile, headers=key)
        assert response.status_code == 200
        payload = response.json()
        assert payload["expires_in"] == settings.jwt.ttl_seconds
        assert payload["token_type"] == "bearer"
        assert decode_access_token(payload["access_token"], settings=settings.jwt) == 42
        assert response.headers["Cache-Control"] == "no-store"
        repository.return_value.upsert_from_telegram.assert_called_once()


@pytest.mark.parametrize("kind", ["missing", "invalid", "expired", "wrong_signature"])
def test_reject_invalid_tokens(api: FastAPI, kind: str) -> None:
    """Reject absent, corrupted, expired and incorrectly signed JWTs with 401."""
    settings = get_settings().jwt
    now = int(time())
    headers = {}
    if kind != "missing":
        key = settings.secret.get_secret_value()
        if kind == "wrong_signature":
            key = "different-secret-used-only-in-tests-123456"
        token = jwt.encode(
            {
                "sub": "42",
                "iat": now - 120,
                "exp": now - 60 if kind == "expired" else now + 900,
            },
            key,
            algorithm=JWT_ALGORITHM,
        )
        if kind == "invalid":
            token = "not-a-jwt"
        headers = {"Authorization": f"Bearer {token}"}
    with TestClient(api) as client:
        assert client.get("/stats", headers=headers).status_code == 401
        with patch("calorie_diary.api.routes.history.HistoryService") as service:
            assert client.delete("/history", headers=headers).status_code == 401
            service.assert_not_called()


@pytest.mark.parametrize(
    "query", ["limit=0", "limit=-1", "offset=-1", "day=invalid", "product_code="]
)
def test_invalid_history_parameters(api: FastAPI, query: str) -> None:
    """Reject invalid pagination and filter values before the history query."""
    with (
        TestClient(api) as client,
        patch("calorie_diary.api.routes.history.HistoryService") as service,
    ):
        assert client.get(f"/history?{query}", headers=_bearer()).status_code == 422
        service.assert_not_called()


def test_invalid_auth_payload(api: FastAPI) -> None:
    """Return 422 for invalid JSON values even with correct bot credentials."""
    key = {"X-Bot-API-Key": get_settings().bot.api_key.get_secret_value()}
    with TestClient(api) as client:
        response = client.post(
            "/auth/token", json={"telegram_id": -1, "first_name": ""}, headers=key
        )
        assert response.status_code == 422
