"""Run all BASE acceptance checks in a disposable Docker Compose project.

Requires Docker with Compose and Python 3.9 or newer. No existing database is contacted.
The generated credentials, test containers, and volume are removed on exit.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import hmac
import json
import os
import secrets
import socket
import struct
import subprocess
import tempfile
import time
import zlib
from collections.abc import Callable
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def require(condition: bool, message: str) -> None:
    """Raise a clear failure even if Python optimization is enabled."""
    if not condition:
        raise AssertionError(message)


def passed(message: str) -> None:
    """Record a verified acceptance criterion without printing secrets."""
    print(f"PASS: {message}", flush=True)


def free_port() -> int:
    """Select an unused local TCP port for this isolated API instance."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def png_image() -> bytes:
    """Generate a valid synthetic RGB PNG without any external dependencies."""

    def chunk(name: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + name
            + data
            + struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF)
        )

    width = height = 64
    row = b"\0" + bytes((145, 88, 24)) * width
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def expired_token(secret: str, subject: str) -> str:
    """Create a correctly signed but expired JWT for a negative test."""

    def b64(data: bytes) -> bytes:
        return base64.urlsafe_b64encode(data).rstrip(b"=")

    now = int(time.time())
    header = b64(b'{"alg":"HS256","typ":"JWT"}')
    payload = b64(
        json.dumps({"sub": subject, "iat": now - 120, "exp": now - 60}).encode()
    )
    body = header + b"." + payload
    signature = hmac.new(secret.encode(), body, hashlib.sha256).digest()
    return (body + b"." + b64(signature)).decode()


def claims(token: str) -> dict[str, Any]:
    """Read JWT claims for assertions; signature is tested by the actual API."""
    payload = token.split(".")[1]
    result: dict[str, Any] = json.loads(
        base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
    )
    return result


class Api:
    """Call the real HTTP service with standard-library requests."""

    def __init__(self, port: int) -> None:
        """Target only the isolated local Compose service."""
        self.base = f"http://127.0.0.1:{port}"

    def request(
        self,
        method: str,
        path: str,
        expected: int = 200,
        *,
        token: str | None = None,
        body: dict[str, Any] | None = None,
        file: bytes | None = None,
        bot_key: str | None = None,
    ) -> dict[str, Any]:
        """Send a request, check its status, then decode the JSON response."""
        headers: dict[str, str] = {}
        data = None
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        if bot_key is not None:
            headers["X-Bot-API-Key"] = bot_key
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if file is not None:
            boundary = secrets.token_hex(16)
            data = (
                (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                    'filename="test.png"\r\nContent-Type: image/png\r\n\r\n'
                ).encode()
                + file
                + f"\r\n--{boundary}--\r\n".encode()
            )
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        request = Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=20) as response:
                code, raw = response.status, response.read()
        except HTTPError as error:
            code, raw = error.code, error.read()
        require(code == expected, f"{method} {path}: expected {expected}, got {code}")
        result: dict[str, Any] = json.loads(raw)
        return result

    def wait_ready(self, timeout: int = 180) -> None:
        """Wait until both the database and trained model are ready."""
        deadline = time.monotonic() + timeout
        last_error = "no HTTP response received"
        while time.monotonic() < deadline:
            try:
                body = self.request("GET", "/health")
                if body == {
                    "status": "ready",
                    "database_ready": True,
                    "inference_ready": True,
                }:
                    return
                last_error = "health response reports a non-ready service"
            except (AssertionError, OSError, HTTPException, ValueError) as error:
                # Docker can publish the port before Uvicorn accepts connections.
                # RemoteDisconnected, connection resets and 503 are transient here.
                last_error = f"{type(error).__name__}: {error}"
            time.sleep(min(2, max(0, deadline - time.monotonic())))
        raise RuntimeError(
            f"API not ready after {timeout}s. Last health check: {last_error}"
        )


def check_api(
    api: Api, bot_key: str, jwt_secret: str, restart: Callable[[], None]
) -> None:
    """Verify real inference, auth, history, pagination and restart persistence."""
    info = api.request("GET", "/info")
    require(
        bool(info["description"])
        and info["num_classes"] == 123
        and info["inference_ready"],
        "Unexpected /info",
    )
    spec = api.request("GET", "/openapi.json")
    require(
        {"InfoResponse", "TokenRequest", "TokenResponse", "PredictionResponse"}
        <= spec["components"]["schemas"].keys(),
        "OpenAPI lacks Pydantic schemas",
    )
    with urlopen(api.base + "/docs", timeout=10) as response:
        require(response.status == 200, "Swagger UI unavailable")
    passed("API, /info, OpenAPI schemas and /docs")

    profile_a = {"telegram_id": 100001, "first_name": "Smoke A"}
    profile_b = {"telegram_id": 100002, "first_name": "Smoke B"}
    api.request("POST", "/auth/token", 401, body=profile_a)
    api.request("POST", "/auth/token", 401, body=profile_a, bot_key="incorrect")
    api.request(
        "POST",
        "/auth/token",
        422,
        body={"telegram_id": -1, "first_name": ""},
        bot_key=bot_key,
    )
    result_a = api.request("POST", "/auth/token", body=profile_a, bot_key=bot_key)
    result_b = api.request("POST", "/auth/token", body=profile_b, bot_key=bot_key)
    token_a, token_b = result_a["access_token"], result_b["access_token"]
    a, b = claims(token_a), claims(token_b)
    require(
        int(a["sub"]) > 0 and a["sub"] != b["sub"] and a["exp"] > a["iat"],
        "JWT claims incorrect",
    )
    invalid_tokens = (None, "invalid", expired_token(jwt_secret, a["sub"]))
    for token in invalid_tokens:
        api.request("GET", "/stats", 401, token=token)
    api.request("GET", "/stats", token=token_a)
    passed("JWT issuance, signed user identity, expiration and 401 responses")

    image = png_image()
    api.request("POST", "/forward", 401, file=image)
    api.request("POST", "/forward", 422, token=token_a)
    api.request("POST", "/forward", 400, token=token_a, file=b"invalid image")
    saved = [
        api.request("POST", "/forward", token=token_a, file=image) for _ in range(5)
    ]
    saved_b = api.request("POST", "/forward", token=token_b, file=image)
    for item in [*saved, saved_b]:
        require(
            item["prediction_id"] > 0 and len(item["candidates"]) == 3,
            "Invalid inference result",
        )
        require(
            [c["rank"] for c in item["candidates"]] == [1, 2, 3],
            "Invalid candidate ranks",
        )
    require(
        len({item["prediction_id"] for item in saved}) == 5,
        "Predictions not uniquely persisted",
    )
    passed("real image inference, validation and SQLAlchemy persistence")

    def history(token: str, **filters: Any) -> dict[str, Any]:
        query = "?" + urlencode(filters) if filters else ""
        return api.request("GET", "/history" + query, token=token)

    def ids(page: dict[str, Any]) -> list[int]:
        return [item["prediction_id"] for item in page["items"]]

    complete = history(token_a, limit=100)
    expected_ids = [p["prediction_id"] for p in reversed(saved)]
    require(
        complete["total"] == 5 and ids(complete) == expected_ids,
        "History order or count incorrect",
    )
    require(
        ids(history(token_b)) == [saved_b["prediction_id"]],
        "History leaked another user's data",
    )
    code = saved[0]["candidates"][0]["name"]
    day = (
        datetime.fromisoformat(
            complete["items"][0]["created_at"].replace("Z", "+00:00")
        )
        .astimezone(ZoneInfo("Europe/Moscow"))
        .date()
        .isoformat()
    )
    page1 = history(token_a, limit=2, offset=0, product_code=code, day=day)
    page2 = history(token_a, limit=2, offset=2, product_code=code, day=day)
    page3 = history(token_a, limit=2, offset=4, product_code=code, day=day)
    require(
        page1["total"] == page2["total"] == page3["total"] == 5,
        "Filtered total incorrect",
    )
    require(
        ids(page1) + ids(page2) + ids(page3) == expected_ids,
        "Pagination has omissions or duplicates",
    )
    empty = history(token_a, product_code="not_a_model_class")
    require(
        empty["total"] == 0 and empty["items"] == [], "Nonmatching filter is not empty"
    )
    for query in ("limit=0", "limit=-1", "offset=-1"):
        api.request("GET", "/history?" + query, 422, token=token_a)
    passed("filter before pagination, stable ordering, two pages and empty results")

    metrics = api.request("GET", "/stats", token=token_a)
    require(
        metrics["request_count"] == 9 and metrics["error_count"] == 3,
        "Forward counters incorrect",
    )
    require(
        0 <= metrics["p50_ms"] <= metrics["p95_ms"], "Latency percentiles incorrect"
    )
    passed("global error count, p50 and p95 statistics")

    restart()
    token_a = api.request("POST", "/auth/token", body=profile_a, bot_key=bot_key)[
        "access_token"
    ]
    token_b = api.request("POST", "/auth/token", body=profile_b, bot_key=bot_key)[
        "access_token"
    ]
    require(claims(token_a)["sub"] == a["sub"], "User identity changed after restart")
    require(
        ids(history(token_a, limit=100)) == expected_ids,
        "Predictions did not survive restart",
    )
    passed("users and predictions persist after application and database restart")

    for token in invalid_tokens:
        api.request("DELETE", "/history", 401, token=token)
        require(
            ids(history(token_a, limit=100)) == expected_ids,
            "Unauthorized deletion modified data",
        )
    api.request("DELETE", "/history?limit=1", 422, token=token_a)
    require(
        ids(history(token_a, limit=100)) == expected_ids,
        "Invalid deletion modified data",
    )
    removed = api.request("DELETE", "/history", token=token_a)
    require(
        removed["deleted_count"] == 5,
        "Deletion did not affect exactly the user's history",
    )
    require(history(token_a)["items"] == [], "Deletion not visible through API")
    require(
        ids(history(token_b)) == [saved_b["prediction_id"]],
        "Deletion affected another user",
    )
    restart()
    token_a = api.request("POST", "/auth/token", body=profile_a, bot_key=bot_key)[
        "access_token"
    ]
    token_b = api.request("POST", "/auth/token", body=profile_b, bot_key=bot_key)[
        "access_token"
    ]
    require(history(token_a)["total"] == 0, "Deleted history returned after restart")
    require(
        ids(history(token_b)) == [saved_b["prediction_id"]],
        "Other user's data was lost",
    )
    passed("protected deletion, user isolation and durable deletion after restart")


def main() -> None:
    """Build and exercise a uniquely named, disposable Compose stack."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("CNN", "MobileNet-v3-Large"), default="CNN")
    parser.add_argument(
        "--ready-timeout",
        type=int,
        default=300,
        help="maximum seconds to wait for API readiness after startup or restart",
    )
    args = parser.parse_args()
    if args.ready_timeout <= 0:
        parser.error("--ready-timeout must be positive")
    try:
        subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        parser.exit(1, "Docker engine is not available. Start Docker Desktop first.\n")
    project = "diary-smoke-" + secrets.token_hex(5)
    port = free_port()
    jwt_secret, bot_key = secrets.token_hex(32), secrets.token_hex(32)
    variables = {
        "DB_PASSWORD": secrets.token_hex(24),
        "JWT_SECRET": jwt_secret,
        "BOT_API_KEY": bot_key,
        "JWT_TTL_SECONDS": "900",
        "MODEL_NAME": args.model,
        "API_PORT": str(port),
    }
    # Do not let inherited development credentials override the isolated file.
    environment = {k: v for k, v in os.environ.items() if k not in variables}
    with tempfile.TemporaryDirectory(prefix="diary-smoke-") as directory:
        env_file = Path(directory) / ".env.compose"
        env_file.write_text("\n".join(f"{k}={v}" for k, v in variables.items()) + "\n")
        env_file.chmod(0o600)
        base = [
            "docker",
            "compose",
            "--project-name",
            project,
            "--env-file",
            str(env_file),
            "-f",
            str(ROOT / "compose.yaml"),
        ]

        def compose(*command: str, capture: bool = False) -> str:
            result = subprocess.run(
                [*base, *command],
                cwd=ROOT,
                env=environment,
                check=True,
                text=True,
                stdout=subprocess.PIPE if capture else None,
            )
            return result.stdout.strip() if capture else ""

        api = Api(port)

        def restart() -> None:
            compose("restart", "db", "api")
            api.wait_ready(args.ready_timeout)

        print(f"Disposable project: {project} (port {port})", flush=True)
        try:
            compose("config", "--quiet")
            compose("up", "-d", "--build")
            api.wait_ready(args.ready_timeout)
            require(
                compose("exec", "-T", "api", "id", "-u", capture=True) == "10001",
                "Container runs with unexpected UID",
            )
            passed("image build, Docker Compose and non-root user")
            sql = (
                "SELECT version_num FROM alembic_version; "
                "SELECT count(*) FROM model_classes; "
                "SELECT count(*) FROM information_schema.tables "
                "WHERE table_schema='public' AND table_name IN "
                "('users','model_classes','products','class_products',"
                "'predictions','prediction_candidates','meals');"
            )
            result = compose(
                "exec",
                "-T",
                "db",
                "psql",
                "-U",
                "diary",
                "-d",
                "calorie_diary",
                "-At",
                "-c",
                sql,
                capture=True,
            )
            require(
                result.splitlines() == ["0002", "123", "7"],
                "Unexpected migrations, seed rows or schema",
            )
            passed("Alembic head applied to empty PostgreSQL; seven tables, 123 labels")
            check_api(api, bot_key, jwt_secret, restart)
            print("ALL BASE ACCEPTANCE CHECKS PASSED", flush=True)
        except Exception:
            # Collect evidence before removing the isolated test stack.
            print("Acceptance test failed. Docker service status and logs:", flush=True)
            with contextlib.suppress(subprocess.CalledProcessError):
                compose("ps", "-a")
            with contextlib.suppress(subprocess.CalledProcessError):
                compose("logs", "--no-color", "--tail", "100", "api", "migrate", "db")
            raise
        finally:
            # This project name and its data were generated solely for this test.
            with contextlib.suppress(subprocess.CalledProcessError):
                compose("down", "--volumes", "--remove-orphans")


if __name__ == "__main__":
    main()
