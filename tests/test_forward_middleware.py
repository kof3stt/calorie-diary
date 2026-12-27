"""Exercise ASGI response lifecycle and failure cases."""

import asyncio
from types import SimpleNamespace

import pytest
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from calorie_diary.api.middleware.stats import ForwardStatsMiddleware
from calorie_diary.services.stats import ForwardStats


def scope_for(
    stats: ForwardStats, method: str = "POST", path: str = "/forward"
) -> Scope:
    """Build an HTTP scope sharing statistics with other requests."""
    return {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": b"x=1",
        "app": SimpleNamespace(state=SimpleNamespace(forward_stats=stats)),
    }


async def receive() -> Message:
    """Return a simple ASGI request event."""
    return {"type": "http.request", "body": b"", "more_body": False}


async def send(message: Message) -> None:
    """Accept an ASGI response message."""


def run(app: ASGIApp, scope: Scope, output: Send = send) -> None:
    """Run one request against the middleware."""
    asyncio.run(ForwardStatsMiddleware(app)(scope, receive, output))


def responding(code: int) -> ASGIApp:
    """Create an app sending headers followed by two body chunks."""

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": code, "headers": []})
        await send({"type": "http.response.body", "body": b"part", "more_body": True})
        await send({"type": "http.response.body", "body": b"end"})

    return app


@pytest.mark.parametrize("code", [200, 401, 422, 400, 413, 415, 500, 503])
def test_only_complete_body_records(code: int) -> None:
    """Measure the complete HTTP lifecycle and count early error responses."""
    stats = ForwardStats()
    sent: list[Message] = []

    async def output(message: Message) -> None:
        assert stats.snapshot().request_count == 0
        sent.append(message)

    run(responding(code), scope_for(stats), output)
    assert len(sent) == 3
    result = stats.snapshot()
    assert result.request_count == 1
    assert result.error_count == int(code >= 400)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/forward"),
        ("OPTIONS", "/forward"),
        ("POST", "/forward/"),
        ("POST", "/forward-extra"),
        ("GET", "/health"),
        ("GET", "/stats"),
    ],
)
def test_ignores_other_routes(method: str, path: str) -> None:
    """Count only HTTP POST requests at the exact forward path."""
    stats = ForwardStats()
    run(responding(200), scope_for(stats, method, path))
    assert stats.snapshot().request_count == 0


def test_non_http_scope_passes_through() -> None:
    """Lifespan and websocket scopes need no HTTP keys or collector."""
    calls: list[Scope] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        calls.append(scope)

    for scope in [{"type": "lifespan"}, {"type": "websocket"}]:
        run(app, scope)
    assert len(calls) == 2


def test_exception_before_headers_counts_one_500() -> None:
    """Measure an unexpected error before any response begins."""
    stats = ForwardStats()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        raise RuntimeError("failure")

    with pytest.raises(RuntimeError):
        run(app, scope_for(stats))
    assert stats.snapshot().request_count == stats.snapshot().error_count == 1


@pytest.mark.parametrize("finished", [False, True])
def test_exception_after_headers(finished: bool) -> None:
    """Ignore incomplete responses; never double-count a finished response."""
    stats = ForwardStats()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send(
            {"type": "http.response.body", "body": b"x", "more_body": not finished}
        )
        raise RuntimeError("failure")

    with pytest.raises(RuntimeError):
        run(app, scope_for(stats))
    assert stats.snapshot().request_count == int(finished)
    assert stats.snapshot().error_count == 0


@pytest.mark.parametrize("exc", [ClientDisconnect, asyncio.CancelledError])
def test_disconnect_or_cancellation(exc: type[BaseException]) -> None:
    """Propagate client cancellation without manufacturing a latency."""
    stats = ForwardStats()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        raise exc()

    with pytest.raises(exc):
        run(app, scope_for(stats))
    assert stats.snapshot().request_count == 0


def test_failed_send_does_not_count_response() -> None:
    """The last body must be handed to the ASGI server successfully."""
    stats = ForwardStats()

    async def output(message: Message) -> None:
        if message["type"] == "http.response.body" and not message.get("more_body"):
            raise OSError("disconnected")

    with pytest.raises(OSError):
        run(responding(200), scope_for(stats), output)
    assert stats.snapshot().request_count == 0
