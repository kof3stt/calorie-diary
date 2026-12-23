"""Provide shared FastAPI dependencies for the calorie diary."""

from collections.abc import Iterator
from typing import Annotated, Protocol

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session, sessionmaker

from calorie_diary.schemas.predictions import PredictionResponse

bearer_scheme: HTTPBearer = HTTPBearer(bearerFormat="JWT", auto_error=False)


class ModelStateView(Protocol):
    """Describe the model state exposed to API routes."""

    @property
    def model_name(self) -> str: ...

    @property
    def num_classes(self) -> int: ...

    @property
    def inference_ready(self) -> bool: ...


class PredictionServiceProtocol(Protocol):
    """Describe the prediction operation required by POST /forward."""

    def predict_and_save(self, *, user_id: int, data: bytes) -> PredictionResponse:
        """Classify an image and save the prediction for the given user."""
        ...


def get_session(request: Request) -> Iterator[Session]:
    """Provide a database session for the current request.

    Yields:
        A session whose transactions are managed by the service layer.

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


def get_current_user_id(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> int:
    """Resolve the internal user ID from a verified bearer token.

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

    # Keep isolated route tests independent of the application settings.
    from calorie_diary.core import security

    try:
        return security.decode_access_token(credentials.credentials)
    except security.InvalidAccessTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Недействительный или просроченный токен",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        ) from None


def get_model_state(request: Request) -> ModelStateView:
    """Return the application model state, including an unready model."""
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
    """Require a ready model and a session before creating the service."""
    if not state.inference_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель не готова",
        )

    # Build PredictionService here once the ML and storage modules are available.
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Сервис предсказаний пока недоступен",
    )
