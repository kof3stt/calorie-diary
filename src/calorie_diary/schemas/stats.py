"""Define response schemas for food diary and service statistics."""

from datetime import date
from typing import Self

from pydantic import BaseModel, Field, model_validator

from calorie_diary.schemas.products import Nutrition


class DailyStatsResponse(BaseModel):
    """Represent a user's nutrition totals for one calendar day.

    Attributes:
        day: Local calendar date of the summary.
        timezone: IANA time zone used to determine the day boundaries.
        entry_count: Number of food diary entries included in the summary.
        total_nutrition: Sum of the nutritional values of all included portions.
    """

    day: date = Field(
        description="Дата, за которую рассчитана статистика",
        examples=["2026-12-23", "2026-12-24"],
    )
    timezone: str = Field(
        min_length=1,
        description="Часовой пояс, по которому определены границы суток",
        examples=["Europe/Moscow", "Asia/Yekaterinburg"],
    )
    entry_count: int = Field(
        ge=0,
        description="Количество записей в дневнике за выбранный день",
        examples=[0, 2, 5],
    )
    total_nutrition: Nutrition = Field(
        description="Суммарная пищевая ценность всех порций за выбранный день",
    )


class ServiceStatsResponse(BaseModel):
    """Summarize POST /forward requests handled by the current process.

    Attributes:
        request_count: Total number of completed requests since startup.
        error_count: Number of requests that returned a 4xx or 5xx status.
        p50_ms: Median response time over the last 500 requests, in milliseconds.
        p95_ms: 95th percentile of the same response times, in milliseconds.
    """

    request_count: int = Field(
        ge=0,
        description="Количество завершённых запросов к /forward с запуска процесса",
        examples=[0, 1, 1250],
    )
    error_count: int = Field(
        ge=0,
        description="Количество ответов /forward со статусом 4xx или 5xx",
        examples=[0, 1, 12],
    )
    p50_ms: float | None = Field(
        ge=0,
        allow_inf_nan=False,
        description="Медиана времени ответа за последние 500 запросов, мс",
        examples=[None, 84.5, 120.3],
    )
    p95_ms: float | None = Field(
        ge=0,
        allow_inf_nan=False,
        description="95-й перцентиль времени ответа за последние 500 запросов, мс",
        examples=[None, 84.5, 245.7],
    )

    @model_validator(mode="after")
    def validate_stats(self) -> Self:
        """Check that request counts and response times are consistent.

        Returns:
            The validated service statistics.

        Raises:
            ValueError: If the counters or percentiles are inconsistent.
        """
        if self.error_count > self.request_count:
            raise ValueError("Количество ошибок превышает количество запросов")

        if self.request_count == 0:
            if self.p50_ms is not None or self.p95_ms is not None:
                raise ValueError("Без запросов оба перцентиля должны быть null")
        elif self.p50_ms is None or self.p95_ms is None:
            raise ValueError("Для завершённых запросов нужны оба перцентиля")
        elif self.p50_ms > self.p95_ms:
            raise ValueError("p50_ms не может превышать p95_ms")

        return self
