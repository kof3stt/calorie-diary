"""Translate known application errors into safe HTTP responses."""

import logging
from typing import Final

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from calorie_diary.db.session import is_database_unavailable
from calorie_diary.ml.errors import (
    ImageInputError,
    ImageLimitError,
    InferenceError,
    ModelLoadError,
    UnsupportedImageError,
)
from calorie_diary.services.errors import (
    HistoryDataError,
    InvalidPredictionError,
    UnknownModelClassError,
)

logger = logging.getLogger(__name__)

_ERROR_RESPONSES: Final[dict[type[Exception], tuple[int, str]]] = {
    ImageInputError: (400, "Файл пуст или изображение повреждено"),
    ImageLimitError: (
        413,
        "Максимальный размер файла — 10 МиБ, снимка — 20 млн пикселей",
    ),
    UnsupportedImageError: (
        415,
        "Отправьте однокадровое изображение JPEG, PNG или WebP",
    ),
    ModelLoadError: (503, "Модель не готова"),
    InferenceError: (500, "Ошибка при выполнении прогноза"),
    UnknownModelClassError: (503, "Справочник классов не согласован с моделью"),
    InvalidPredictionError: (500, "Не удалось сформировать корректный прогноз"),
    HistoryDataError: (500, "Не удалось сформировать историю предсказаний"),
}


def _error_details(exc: Exception) -> tuple[int, str]:
    """Resolve the HTTP status and public message for a registered error.

    Args:
        exc: Exception raised while processing the request.

    Returns:
        HTTP status code and a message suitable for the client.
    """
    if isinstance(exc, SQLAlchemyError):
        if is_database_unavailable(exc):
            return 503, "База данных недоступна"
        return 500, "Ошибка при работе с базой данных"

    for error_type, response in _ERROR_RESPONSES.items():
        if isinstance(exc, error_type):
            return response

    return 500, "Внутренняя ошибка сервера"


async def _handle_error(request: Request, exc: Exception) -> JSONResponse:
    """Log server failures without exposing request data or raw exception text.

    Args:
        request: Incoming HTTP request.
        exc: Exception matched by FastAPI.

    Returns:
        JSON response with a public detail field.
    """
    status_code, detail = _error_details(exc)

    if status_code >= 500:
        logger.error(
            "%s %s -> %d (%s, cause=%s)",
            request.method,
            request.url.path,
            status_code,
            type(exc).__name__,
            type(exc.__cause__).__name__ if exc.__cause__ is not None else "-",
        )

    return JSONResponse(status_code=status_code, content={"detail": detail})


def register_exception_handlers(app: FastAPI) -> None:
    """Register handlers for known application and database errors.

    Args:
        app: FastAPI application being configured.
    """
    for error_type in _ERROR_RESPONSES:
        app.add_exception_handler(error_type, _handle_error)

    app.add_exception_handler(SQLAlchemyError, _handle_error)
