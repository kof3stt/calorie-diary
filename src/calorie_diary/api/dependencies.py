"""Provide shared FastAPI dependencies for the calorie diary."""

from collections.abc import Generator
from secrets import compare_digest
from typing import Annotated, Protocol

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session, sessionmaker

from calorie_diary.core.config import get_settings
from calorie_diary.schemas.predictions import PredictionResponse

bot_api_key_scheme: APIKeyHeader = APIKeyHeader(
    name="X-Bot-API-Key",
    scheme_name="BotAPIKey",
    auto_error=False,
)

bearer_scheme: HTTPBearer = HTTPBearer(bearerFormat="JWT", auto_error=False)


class ModelStateView(Protocol):
    """Describe the model state exposed to diagnostic routes."""

    @property
    def model_name(self) -> str:
        """Name of the configured classification model."""
        ...

    @property
    def num_classes(self) -> int:
        """Number of classes the model can predict."""
        ...

    @property
    def inference_ready(self) -> bool:
        """Whether the model has been loaded and warmed up."""
        ...


class PredictionServiceProtocol(Protocol):
    """Describe the prediction operation required by POST /forward."""

    def predict_and_save(self, *, user_id: int, data: bytes) -> PredictionResponse:
        """Classify an image and save the prediction for the given user."""
        ...


def get_session(request: Request) -> Generator[Session]:
    """Provide one database session for the current request.

    Args:
        request: Incoming HTTP request.

    Yields:
        A session whose transactions are managed by the caller.

    Raises:
        HTTPException: If the session factory has not been initialized.
    """
    factory: sessionmaker[Session] | None = getattr(
        request.app.state, "session_factory", None
    )
    if factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Фабрика сессий БД не инициализирована",
        )

    with factory() as session:
        yield session


def require_bot_api_key(
    api_key: Annotated[str | None, Depends(bot_api_key_scheme)],
) -> None:
    """Verify the bot's shared key before issuing a user token.

    Args:
        api_key: Value of the X-Bot-API-Key header.

    Raises:
        HTTPException: If the key is missing or invalid.
    """
    expected_key = get_settings().bot.api_key.get_secret_value()
    if (
        not api_key
        or not api_key.isascii()
        or not compare_digest(api_key, expected_key)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется действующий ключ бота",
            headers={"WWW-Authenticate": "APIKey"},
        )


def get_current_user_id(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> int:
    """Resolve the internal user ID from a verified bearer token.

    Args:
        credentials: Bearer credentials from the Authorization header.

    Returns:
        Internal primary key from the users table.

    Raises:
        HTTPException: If the token is missing, invalid or expired.
    """
    if credentials is None or not credentials.credentials.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется токен доступа",
            headers={"WWW-Authenticate": "Bearer"},
        )

    from calorie_diary.core import security

    try:
        return security.decode_access_token(
            credentials.credentials,
            settings=get_settings().jwt,
        )
    except security.InvalidAccessTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Недействительный или просроченный токен",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        ) from None


def get_model_state(request: Request) -> ModelStateView:
    """Return the shared model state, including an unready model.

    Args:
        request: Incoming HTTP request.

    Returns:
        Model information available to diagnostic routes.

    Raises:
        HTTPException: If the model state has not been initialized.
    """
    state: ModelStateView | None = getattr(request.app.state, "model_state", None)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Состояние модели не инициализировано",
        )
    return state


def get_prediction_service(
    state: Annotated[ModelStateView, Depends(get_model_state)],
    session: Annotated[Session, Depends(get_session)],
) -> PredictionServiceProtocol:
    """Bind the shared predictor to storage for the current request.

    Args:
        state: Model state initialized during application startup.
        session: Database session for the current request.

    Returns:
        A service that classifies an image and saves the result.

    Raises:
        HTTPException: If the predictor is unavailable.
    """
    from calorie_diary.services.prediction_storage import PredictionStorageService
    from calorie_diary.services.predictions import ModelState, PredictionService

    if not isinstance(state, ModelState) or state.predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель не готова",
        )

    return PredictionService(
        predictor=state.predictor,
        storage=PredictionStorageService(session),
    )
