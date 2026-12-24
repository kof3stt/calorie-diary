"""Measure complete POST /forward responses at the ASGI boundary."""

from time import perf_counter_ns

from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from calorie_diary.services.stats import ForwardStats


class ForwardStatsMiddleware:
    """Observe forward requests without changing their ASGI messages."""

    def __init__(self, app: ASGIApp) -> None:
        """Store the wrapped application.

        Args:
            app: Inner ASGI application.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Record exactly one measurement for each completed forward response.

        Args:
            scope: ASGI connection scope.
            receive: Original ASGI receive callable.
            send: Original ASGI send callable.

        Raises:
            Exception: Propagates errors from the wrapped ASGI application.
        """
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] != "/forward"
        ):
            await self.app(scope, receive, send)
            return

        stats: ForwardStats = scope["app"].state.forward_stats
        started = perf_counter_ns()
        status: int | None = None
        finished = False
        send_failed = False

        def commit(code: int) -> None:
            """Store the response duration once."""
            nonlocal finished
            if not finished:
                finished = True
                stats.record(
                    status_code=code,
                    elapsed_ms=(perf_counter_ns() - started) / 1_000_000,
                )

        async def watch(message: Message) -> None:
            """Forward a message and observe the final successful body send."""
            nonlocal status, send_failed
            if message["type"] == "http.response.start":
                status = int(message["status"])

            try:
                await send(message)
            except Exception:
                send_failed = True
                raise
            if (
                message["type"] == "http.response.body"
                and not message.get("more_body", False)
                and status is not None
            ):
                commit(status)

        try:
            await self.app(scope, receive, watch)
        except ClientDisconnect:
            raise
        except Exception:
            if status is None and not send_failed:
                commit(500)
            raise
