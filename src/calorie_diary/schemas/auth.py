"""Define schemas for Telegram user authentication."""

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field


class TokenRequest(BaseModel):
    """Describe the Telegram user requesting access to the API.

    Attributes:
        telegram_id: Unique identifier of the sender in Telegram.
        first_name: First name from the Telegram profile.
        last_name: Last name from the Telegram profile, if available.
        username: Telegram username without the leading at sign, if available.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    telegram_id: int = Field(
        strict=True,
        gt=0,
        lt=2**52,
        description="Идентификатор пользователя в Telegram",
        examples=[123456789, 5123456789],
    )
    first_name: str = Field(
        min_length=1,
        description="Имя пользователя в Telegram",
        examples=["Алексей", "Анна"],
    )
    last_name: str | None = Field(
        default=None,
        min_length=1,
        description="Фамилия пользователя в Telegram",
        examples=["Иванов", "Петрова", None],
    )
    username: str | None = Field(
        default=None,
        min_length=1,
        description="Тег пользователя в Telegram без символа @",
        examples=["alex_example", "anna_example", None],
    )


class TokenResponse(BaseModel):
    """Represent an access token issued by the API.

    Attributes:
        access_token: Signed JWT for the authenticated user.
        token_type: Authentication scheme for the Authorization header.
        expires_in: Lifetime of the access token in seconds.
    """

    access_token: str = Field(
        min_length=1,
        repr=False,
        description="JWT для доступа к защищённым маршрутам API",
        examples=["<access_token>"],
    )
    token_type: Literal["bearer"] = Field(
        default="bearer",
        description="Схема аутентификации для заголовка Authorization",
        examples=["bearer"],
    )
    expires_in: int = Field(
        gt=0,
        description="Срок действия токена в секундах",
        examples=[900, 1800, 3600],
    )
