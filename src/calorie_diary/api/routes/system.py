"""Define HTTP endpoints for service information and system status.

Attributes:
    router: Router for system endpoints.
"""

from fastapi import APIRouter

from calorie_diary.core.config import settings
from calorie_diary.schemas.system import InfoResponse

router: APIRouter = APIRouter(tags=["System"])


@router.get(
    "/info",
    summary="Информация о сервисе и модели",
    description=(
        "Возвращает назначение сервиса, параметры модели и её готовность к работе"
    ),
)
def get_info() -> InfoResponse:
    """Return information about the service and its classifier.

    Returns:
        Service description, model metadata, and inference readiness.
    """
    return InfoResponse(
        description="Распознавание продукта по фото и расчёт КБЖУ по массе порции",
        model_name=settings.model_name,
        num_classes=123,
        model_version=None,
        inference_ready=False,
    )
