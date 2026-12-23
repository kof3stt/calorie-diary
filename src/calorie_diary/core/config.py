"""Define settings for the API, database, authentication and inference."""

from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Final, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

JWT_ALGORITHM: Final[str] = "HS256"


class ModelName(StrEnum):
    """Enumerate supported neural network architectures."""

    CNN = "CNN"
    RESNET_18 = "ResNet-18"
    MOBILENET_V3_LARGE = "MobileNet-v3-Large"


class ModelDevice(StrEnum):
    """Enumerate supported inference devices."""

    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


MODEL_FILENAMES: Final[dict[ModelName, str]] = {
    ModelName.CNN: "cnn.pt",
    ModelName.RESNET_18: "resnet18.pt",
    ModelName.MOBILENET_V3_LARGE: "mobilenet_v3_large.pt",
}


class Settings(BaseSettings):
    """Load application settings from the environment and the local .env file.

    Attributes:
        app_name: Application title displayed in the API documentation.
        app_version: Version of the FastAPI application.
        app_timezone: IANA time zone for calendar-day filters.
        database_url: SQLAlchemy connection URL for PostgreSQL.
        jwt_secret: Secret used to sign and verify access tokens.
        jwt_ttl_seconds: Lifetime of an access token in seconds.
        bot_api_key: Shared key for authenticating the Telegram bot.
        model_name: Neural network architecture selected for inference.
        model_dir: Directory containing model weights.
        model_device: Device requested for inference.
    """

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8-sig",
        extra="forbid",
        hide_input_in_errors=True,
    )

    app_name: str = "Дневник калорий"
    app_version: str = "0.1.0"
    app_timezone: str = "Europe/Moscow"

    database_url: SecretStr = Field(default=..., repr=False)

    jwt_secret: SecretStr = Field(default=..., min_length=32, repr=False)
    jwt_ttl_seconds: int = Field(default=900, gt=0)
    bot_api_key: SecretStr = Field(default=..., min_length=32, repr=False)

    model_name: ModelName = ModelName.CNN
    model_dir: Path = Path("artifacts")
    model_device: ModelDevice = ModelDevice.CPU

    @field_validator("app_timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        """Check that the configured time zone is available."""
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("Invalid APP_TIMEZONE") from exc
        return value

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: SecretStr) -> SecretStr:
        """Check the database driver and name without opening a connection."""
        try:
            url = make_url(value.get_secret_value())
        except (ArgumentError, ValueError):
            raise ValueError("Invalid DATABASE_URL") from None

        if url.drivername != "postgresql+psycopg" or not url.database:
            raise ValueError("Expected postgresql+psycopg and a database name")
        return value

    @model_validator(mode="after")
    def validate_keys(self) -> Self:
        """Require distinct signing and bot keys without whitespace."""
        for secret in (self.jwt_secret, self.bot_api_key):
            key = secret.get_secret_value()
            if not key.isascii() or not key.isprintable() or " " in key:
                raise ValueError("Use printable ASCII keys without spaces")

        if self.jwt_secret == self.bot_api_key:
            raise ValueError("JWT_SECRET and BOT_API_KEY must differ")
        return self

    @property
    def model_path(self) -> Path:
        """Return the path to the selected model weights."""
        return self.model_dir / MODEL_FILENAMES[self.model_name]


settings: Settings = Settings()
