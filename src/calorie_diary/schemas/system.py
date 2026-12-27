"""Define response schemas for system endpoints."""

from pydantic import BaseModel, Field


class InfoResponse(BaseModel):
    """Describe the service and its image classifier.

    Attributes:
        description: Purpose of the service.
        model_name: Name of the configured classifier.
        num_classes: Number of product classes supported by the classifier.
        model_version: Weight version, or None for a plain state dictionary.
        inference_ready: Whether the classifier can process images.
    """

    description: str = Field(
        min_length=1,
        description="Назначение сервиса",
        examples=[
            "Распознавание продукта по фото и расчёт КБЖУ по массе порции",
            "Классификация продуктов питания по фотографии",
        ],
    )
    model_name: str = Field(
        min_length=1,
        description="Название модели классификации продуктов",
        examples=["CNN", "ResNet-18", "MobileNet-v3-Large"],
    )
    num_classes: int = Field(
        gt=0,
        description="Количество распознаваемых классов продуктов",
        examples=[123],
    )
    model_version: str | None = Field(
        min_length=1,
        description="Версия весов. Для текущих моделей возвращается null",
        examples=[None],
    )
    inference_ready: bool = Field(
        description="Готовность модели к обработке изображений",
        examples=[False, True],
    )
