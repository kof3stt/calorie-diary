"""Load settings for the API and its individual components."""

from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Annotated, ClassVar, Self
from zoneinfo import ZoneInfo

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

from calorie_diary.core.constants import MODEL_FILENAMES, ModelDevice, ModelName


class _ComponentSettings(BaseSettings):
    """Read one component's variables from the environment and shared .env file."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8-sig",
        dotenv_filtering="match_prefix",
        extra="forbid",
        hide_input_in_errors=True,
        frozen=True,
    )


class AppSettings(_ComponentSettings):
    """Configure the API title and the time zone for calendar-day filters."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(env_prefix="APP_")

    name: str = Field(default="Calorie Diary", min_length=1)
    timezone: ZoneInfo = Field(default_factory=lambda: ZoneInfo("Europe/Moscow"))

    @property
    def version(self) -> str:
        """Return the version of the installed Calorie Diary package."""
        return metadata.version("calorie-diary")


class DatabaseSettings(_ComponentSettings):
    """Configure the PostgreSQL connection for the API or Alembic."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(env_prefix="DB_")

    host: str = Field(default="localhost", min_length=1)
    port: int = Field(default=5432, ge=1, le=65535)
    name: str = Field(default="calorie_diary", min_length=1)
    user: str = Field(default="diary", min_length=1)
    password: SecretStr = Field(default=..., min_length=1, repr=False)

    @property
    def url(self) -> URL:
        """Build the SQLAlchemy URL without opening a connection."""
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.user,
            password=self.password.get_secret_value(),
            host=self.host,
            port=self.port,
            database=self.name,
        )


def _validate_key(value: SecretStr) -> SecretStr:
    """Require printable ASCII characters without spaces."""
    key = value.get_secret_value()
    if not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("Use printable ASCII characters without spaces")
    return value


type _AuthKey = Annotated[
    SecretStr,
    Field(min_length=32),
    AfterValidator(_validate_key),
]


class JwtSettings(_ComponentSettings):
    """Configure the signing key and lifetime of access tokens."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(env_prefix="JWT_")

    secret: _AuthKey = Field(default=..., repr=False)
    ttl_seconds: int = Field(default=900, gt=0)


class BotSettings(_ComponentSettings):
    """Configure the key the API uses to authenticate the Telegram bot."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(env_prefix="BOT_")

    api_key: _AuthKey = Field(default=..., repr=False)


class ModelSettings(_ComponentSettings):
    """Select the neural network, weights directory and inference device."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(env_prefix="MODEL_")

    name: ModelName = ModelName.CNN
    dir: Path = Path("artifacts")
    device: ModelDevice = ModelDevice.CPU

    @property
    def weights_path(self) -> Path:
        """Return the path to the selected model weights."""
        return self.dir / MODEL_FILENAMES[self.name]


class Settings(BaseModel):
    """Collect and validate all components required by the FastAPI application."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
        frozen=True,
    )

    app: AppSettings = Field(default_factory=AppSettings)
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    jwt: JwtSettings = Field(default_factory=JwtSettings)
    bot: BotSettings = Field(default_factory=BotSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)

    @model_validator(mode="after")
    def validate_keys(self) -> Self:
        """Require distinct keys for signing tokens and authenticating the bot."""
        if self.jwt.secret == self.bot.api_key:
            raise ValueError("JWT_SECRET and BOT_API_KEY must differ")
        return self


@cache
def get_settings() -> Settings:
    """Load the API settings on first use and reuse them within the process."""
    return Settings()
