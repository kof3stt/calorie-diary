"""Readiness of the current application process."""

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator


class HealthResponse(BaseModel):
    """Report overall service readiness and readiness of its components.

    Attributes:
        status: Overall readiness; ready only if both components are ready.
        inference_ready: Whether the model is loaded and warmed up.
        database_ready: Whether the database responds to its readiness query.
    """

    status: Literal["ready", "not_ready"] = Field(
        description="Общая готовность сервиса",
    )
    inference_ready: bool = Field(description="Модель готова")
    database_ready: bool = Field(description="База данных доступна")

    @model_validator(mode="after")
    def validate_status(self) -> Self:
        """Check that the overall status matches both component flags.

        Returns:
            Validated health response.

        Raises:
            ValueError: If the status disagrees with either readiness flag.
        """
        ready = self.inference_ready and self.database_ready
        if (self.status == "ready") != ready:
            raise ValueError("Inconsistent health status")
        return self
