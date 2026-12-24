"""Expose the classifier state without running inference or querying storage."""

from typing import Annotated

from fastapi import APIRouter, Depends

from calorie_diary.api.dependencies import ModelStateView, get_model_state
from calorie_diary.schemas.system import InfoResponse

router = APIRouter(tags=["System"])


@router.get(
    "/info",
    summary="Информация о сервисе и модели",
    description="Возвращает параметры и готовность классификатора",
)
def get_info(
    state: Annotated[ModelStateView, Depends(get_model_state)],
) -> InfoResponse:
    """Report the configured model even when it failed to load."""
    return InfoResponse(
        description="Распознавание продукта по фото и расчёт КБЖУ по массе порции",
        model_name=state.model_name,
        num_classes=state.num_classes,
        model_version=None,
        inference_ready=state.inference_ready,
    )
