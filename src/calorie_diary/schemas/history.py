"""Define query and response schemas for prediction and meal history."""

from datetime import date
from typing import ClassVar, Final, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from calorie_diary.schemas.meals import MealResponse
from calorie_diary.schemas.predictions import PredictionResponse

MAX_PAGE_SIZE: Final[int] = 100


class HistoryParams(BaseModel):
    """Define common query parameters for both histories.

    Attributes:
        day: Local calendar date to filter by, if provided.
        limit: Maximum number of entries to return.
        offset: Number of matching entries to skip.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    day: date | None = Field(
        default=None,
        description="Дата для фильтрации записей",
        examples=["2026-12-23", "2026-12-24"],
    )
    limit: int = Field(
        default=10,
        gt=0,
        le=MAX_PAGE_SIZE,
        description="Максимальное количество записей на странице",
        examples=[5, 10, 20],
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Количество подходящих записей, которые нужно пропустить",
        examples=[0, 10, 20],
    )


class PredictionHistoryParams(HistoryParams):
    """Define filters for prediction history.

    Attributes:
        product_code: Class name of the top-ranked candidate, if specified.
    """

    product_code: str | None = Field(
        default=None,
        min_length=1,
        description="Метка класса на первом месте в предсказании",
        examples=["cheese", "apple", "butter"],
    )


class MealHistoryParams(HistoryParams):
    """Define filters for food diary entries.

    Attributes:
        product_id: Identifier of the selected product, if specified.
    """

    product_id: int | None = Field(
        default=None,
        gt=0,
        description="Идентификатор продукта в справочнике",
        examples=[101, 102],
    )


class PredictionHistoryItem(PredictionResponse):
    """Extend a prediction with the time it was saved.

    Attributes:
        created_at: Time the prediction was saved.
    """

    created_at: AwareDatetime = Field(
        description="Дата и время сохранения предсказания",
        examples=["2026-12-23T09:00:00+03:00", "2026-12-23T12:30:00Z"],
    )


class HistoryPage[ItemT](BaseModel):
    """Represent one page of filtered history.

    Attributes:
        items: Entries on the current page.
        total: Number of matching entries before pagination.
        limit: Maximum number of entries requested.
        offset: Number of matching entries to skip.
    """

    items: list[ItemT] = Field(
        description="Записи на текущей странице",
    )
    total: int = Field(
        ge=0,
        description="Общее количество записей после фильтрации",
        examples=[0, 7, 23],
    )
    limit: int = Field(
        gt=0,
        le=MAX_PAGE_SIZE,
        description="Максимальное количество записей на странице",
        examples=[5, 10, 20],
    )
    offset: int = Field(
        ge=0,
        description="Количество пропускаемых записей",
        examples=[0, 10, 20],
    )

    @model_validator(mode="after")
    def validate_page(self) -> Self:
        """Check that the page contains the expected number of entries.

        Returns:
            The validated page.

        Raises:
            ValueError: If the page size conflicts with the pagination metadata.
        """
        remaining = max(self.total - self.offset, 0)
        expected = min(self.limit, remaining)

        if len(self.items) != expected:
            raise ValueError("Размер страницы не согласуется с total, limit и offset")

        return self


class PredictionHistoryResponse(HistoryPage[PredictionHistoryItem]):
    """Represent a page of saved predictions."""


class MealHistoryResponse(HistoryPage[MealResponse]):
    """Represent a page of food diary entries."""


class HistoryDeleteResponse(BaseModel):
    """Report the result of clearing the current user's prediction history.

    Attributes:
        deleted_count: Number of deleted predictions.
    """

    deleted_count: int = Field(
        ge=0,
        description="Количество удалённых предсказаний текущего пользователя",
        examples=[0, 1, 23],
    )
