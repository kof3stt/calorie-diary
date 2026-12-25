"""Expose endpoints for reading and clearing prediction history."""

from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from calorie_diary.api.dependencies import get_current_user_id, get_session
from calorie_diary.core.config import settings
from calorie_diary.schemas.history import (
    HistoryDeleteResponse,
    PredictionHistoryParams,
    PredictionHistoryResponse,
)
from calorie_diary.services.history import HistoryService

router = APIRouter(prefix="/history", tags=["History"])


@router.get(
    "",
    summary="История предсказаний",
    description=(
        "Возвращает прогнозы от новых к старым. "
        "`day` задаёт календарный день в часовом поясе приложения. "
        "`product_code` фильтрует по метке кандидата на первом месте."
    ),
    responses={
        401: {"description": "Требуется действующий токен"},
        422: {"description": "Некорректные параметры запроса"},
    },
)
def get_history(
    params: Annotated[PredictionHistoryParams, Query()],
    user_id: Annotated[int, Depends(get_current_user_id)],
    session: Annotated[Session, Depends(get_session)],
) -> PredictionHistoryResponse:
    """Return one page of the current user's prediction history.

    Args:
        params: Validated filters and pagination parameters.
        user_id: Internal identifier of the authenticated user.
        session: Database session for the request.

    Returns:
        The requested page and total matching count.

    Raises:
        HTTPException: If the requested day's boundaries cannot be computed.
    """
    service = HistoryService(session, ZoneInfo(settings.app_timezone))
    try:
        return service.get_history(user_id=user_id, params=params)
    except OverflowError as error:
        raise HTTPException(
            status_code=422,
            detail=[
                {
                    "loc": ["query", "day"],
                    "msg": "Дата выходит за допустимый диапазон",
                    "type": "date_out_of_range",
                }
            ],
        ) from error


async def require_empty_delete(request: Request) -> None:
    """Validate that a history deletion has no filters or body.

    Args:
        request: Incoming HTTP request.

    Raises:
        HTTPException: If the request contains query parameters or a body.
    """
    if request.query_params or await request.body():
        raise HTTPException(
            status_code=422,
            detail="Очистка не принимает фильтры и тело",
        )


@router.delete(
    "",
    summary="Очистить историю предсказаний",
    description="Удаляет все прогнозы текущего пользователя. Порции сохраняются.",
    responses={
        401: {"description": "Требуется действующий токен"},
        422: {"description": "Переданы фильтры или тело запроса"},
    },
)
def delete_history(
    user_id: Annotated[int, Depends(get_current_user_id)],
    session: Annotated[Session, Depends(get_session)],
    _: Annotated[None, Depends(require_empty_delete)],
) -> HistoryDeleteResponse:
    """Clear the current user's prediction history.

    Args:
        user_id: Internal identifier of the authenticated user.
        session: Database session for the request.
        _: Result of validating the absence of filters and a request body.

    Returns:
        The number of deleted predictions.
    """
    service = HistoryService(session, ZoneInfo(settings.app_timezone))
    return service.delete_history(user_id=user_id)
