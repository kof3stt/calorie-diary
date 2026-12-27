"""Ensure the Compose acceptance runner tolerates transient startup failures."""

import runpy
from http.client import RemoteDisconnected
from pathlib import Path
from unittest.mock import patch


def test_wait_ready_retries_disconnected_and_unhealthy_responses() -> None:
    """Do not abort if the API port opens before Uvicorn or model readiness."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "smoke_compose.py"
    api = runpy.run_path(str(script))["Api"](8000)
    ready = {"status": "ready", "database_ready": True, "inference_ready": True}
    with (
        patch.object(
            api,
            "request",
            side_effect=[
                RemoteDisconnected("startup"),
                AssertionError("GET /health: expected 200, got 503"),
                ready,
            ],
        ) as request,
        patch("time.sleep"),
    ):
        api.wait_ready(timeout=30)
    assert request.call_count == 3
