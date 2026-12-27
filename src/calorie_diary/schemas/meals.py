"""Define request and response schemas for food diary entries."""

from decimal import Decimal
from typing import ClassVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from calorie_diary.schemas.products import Nutrition


class MealRequest(BaseModel):
    """Describe a portion to add to the food diary.

    Attributes:
        product_id: Identifier of the product selected from the catalog.
        weight_g: Weight of the portion in grams.
        prediction_id: Identifier of the related prediction, if any.
        eaten_at: Time of consumption, if provided by the user.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    product_id: int = Field(
        gt=0,
        description="Идентификатор продукта в справочнике",
        examples=[101, 102],
    )
    weight_g: Decimal = Field(
        gt=0,
        allow_inf_nan=False,
        description="Масса порции в граммах",
        examples=["150", "87.50"],
    )
    prediction_id: int | None = Field(
        default=None,
        gt=0,
        description="Идентификатор связанного предсказания",
        examples=[42, None],
    )
    eaten_at: AwareDatetime | None = Field(
        default=None,
        description="Дата и время приёма пищи с часовым поясом",
        examples=["2026-12-23T09:00:00+03:00", "2026-12-23T12:30:00Z"],
    )


class MealResponse(BaseModel):
    """Represent a saved food diary entry.

    Attributes:
        meal_id: Identifier of the diary entry.
        product_id: Identifier of the selected product.
        name_ru: Russian display name of the product.
        weight_g: Weight of the portion in grams.
        nutrition: Nutritional values calculated for the entire portion.
        prediction_id: Identifier of the related prediction, if any.
        eaten_at: Time of consumption.
        created_at: Time the entry was created.
    """

    meal_id: int = Field(
        gt=0,
        description="Идентификатор записи в дневнике",
        examples=[501, 502],
    )
    product_id: int = Field(
        gt=0,
        description="Идентификатор продукта в справочнике",
        examples=[101, 102],
    )
    name_ru: str = Field(
        min_length=1,
        description="Название продукта на русском языке",
        examples=["Сыр Гауда", "Сыр Моцарелла"],
    )
    weight_g: Decimal = Field(
        gt=0,
        allow_inf_nan=False,
        description="Масса порции в граммах",
        examples=["150", "87.50"],
    )
    nutrition: Nutrition = Field(
        description="Пищевая ценность всей порции",
    )
    prediction_id: int | None = Field(
        gt=0,
        description="Идентификатор связанного предсказания",
        examples=[42, None],
    )
    eaten_at: AwareDatetime = Field(
        description="Дата и время приёма пищи с часовым поясом",
        examples=["2026-12-23T09:00:00+03:00", "2026-12-23T12:30:00Z"],
    )
    created_at: AwareDatetime = Field(
        description="Дата и время создания записи в дневнике",
        examples=["2026-12-23T11:15:00+03:00", "2026-12-23T12:30:00Z"],
    )
