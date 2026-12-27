"""Expose model and database readiness without authentication."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.engine import Engine

from calorie_diary.api.dependencies import ModelStateView, get_model_state
from calorie_diary.schemas.health import HealthResponse
from calorie_diary.services.health import check_health

router = APIRouter(tags=["System"])


@router.get(
    "/health",
    summary="Готовность модели и базы данных",
    description=(
        "Проверяет готовность модели и доступность базы данных. "
        "Возвращает HTTP 200, если оба компонента готовы, иначе — HTTP 503."
    ),
    responses={503: {"model": HealthResponse, "description": "Сервис не готов"}},
)
def get_health(
    request: Request,
    response: Response,
    state: Annotated[ModelStateView, Depends(get_model_state)],
) -> HealthResponse:
    """Return readiness with HTTP 200 or HTTP 503 using one schema.

    Args:
        request: HTTP request holding the shared database engine.
        response: HTTP response whose status and cache policy are set.
        state: Current model state, including an unready model.

    Returns:
        Overall service readiness and individual component flags.
    """
    engine: Engine = request.app.state.engine
    result = check_health(engine=engine, inference_ready=state.inference_ready)
    response.headers["Cache-Control"] = "no-store"
    if result.status == "not_ready":
        response.status_code = 503
    return result
