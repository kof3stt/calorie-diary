"""Issue and verify access tokens for the calorie diary API."""

from time import time
from typing import Final

import jwt

from calorie_diary.core.config import JwtSettings
from calorie_diary.core.constants import JWT_ALGORITHM

MAX_USER_ID: Final[int] = 2**63 - 1


class InvalidAccessTokenError(ValueError):
    """Indicate that an access token cannot be accepted."""


def create_access_token(*, user_id: int, settings: JwtSettings) -> str:
    """Issue a signed access token for a registered user.

    Args:
        user_id: Internal primary key from the users table.
        settings: Signing key and access token lifetime.

    Returns:
        Encoded JWT without the Bearer prefix.

    Raises:
        ValueError: If user_id is not a positive PostgreSQL BIGINT.
    """
    if type(user_id) is not int or not 0 < user_id <= MAX_USER_ID:
        raise ValueError("Invalid user ID")

    issued_at = int(time())
    payload = {
        "sub": str(user_id),
        "iat": issued_at,
        "exp": issued_at + settings.ttl_seconds,
    }

    return jwt.encode(
        payload,
        settings.secret.get_secret_value(),
        algorithm=JWT_ALGORITHM,
    )


def decode_access_token(token: str, *, settings: JwtSettings) -> int:
    """Verify an access token and return the internal user ID.

    Args:
        token: Encoded JWT without the Bearer prefix.
        settings: JWT settings containing the verification key.

    Returns:
        Internal primary key from the users table.

    Raises:
        InvalidAccessTokenError: If the token or its claims are invalid.
    """
    try:
        payload = jwt.decode(
            token,
            settings.secret.get_secret_value(),
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "iat", "exp"]},
        )
        user_id = int(payload["sub"])
    except (jwt.InvalidTokenError, TypeError, ValueError, OverflowError) as exc:
        raise InvalidAccessTokenError("Invalid access token") from exc

    if str(user_id) != payload["sub"] or not 0 < user_id <= MAX_USER_ID:
        raise InvalidAccessTokenError("Invalid user ID")

    issued_at = payload["iat"]
    expires_at = payload["exp"]
    if type(issued_at) is not int or type(expires_at) is not int:
        raise InvalidAccessTokenError("Invalid token timestamps")
    if expires_at <= issued_at:
        raise InvalidAccessTokenError("Invalid token lifetime")

    return user_id
