"""Define schemas for image classification and prediction responses.

Attributes:
    TOP_K: Number of classes returned for each prediction.
"""

from typing import Final

from pydantic import BaseModel, Field, field_validator

TOP_K: Final[int] = 3


class ScoredClass(BaseModel):
    """Represent one class scored by the image classifier.

    Attributes:
        name: Class label from the model checkpoint.
        score: Softmax score computed across all classes.
    """

    name: str = Field(
        min_length=1,
        description="Метка класса",
        examples=["cheese", "butter", "bread"],
    )
    score: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Оценка класса",
        examples=[0.87, 0.08, 0.03],
    )


class PredictionCandidate(ScoredClass):
    """Extend a scored class with its database identity and rank.

    Attributes:
        class_id: Identifier of the class in the database.
        name_ru: Russian display name of the class.
        rank: One-based position in the prediction results.
    """

    class_id: int = Field(
        gt=0,
        description="Идентификатор класса в базе данных",
        examples=[25, 17, 12],
    )
    name_ru: str = Field(
        min_length=1,
        description="Название класса",
        examples=["Сыр", "Сливочное масло", "Хлеб"],
    )
    rank: int = Field(
        ge=1,
        le=TOP_K,
        description="Позиция класса в результатах предсказания",
        examples=[1, 2, 3],
    )


class PredictionResponse(BaseModel):
    """Represent a saved prediction returned by POST /forward.

    Attributes:
        prediction_id: Identifier of the saved prediction.
        model_name: Name of the classifier used for inference.
        model_version: Version of the model weights, if known.
        candidates: Ranked candidates ordered by descending score.
    """

    prediction_id: int = Field(
        gt=0,
        description="Идентификатор сохранённого предсказания",
        examples=[42, 105],
    )
    model_name: str = Field(
        min_length=1,
        description="Название модели",
        examples=["CNN", "ResNet-18", "MobileNet-v3-Large", "MobileNet-v3-Small"],
    )
    model_version: str | None = Field(
        min_length=1,
        description="Версия загруженных весов модели, если она известна",
        examples=[None, "1.0.0", "1.1.0"],
    )
    candidates: list[PredictionCandidate] = Field(
        min_length=TOP_K,
        max_length=TOP_K,
        description="Кандидаты в порядке убывания оценки модели",
    )

    @field_validator("candidates", mode="after")
    @classmethod
    def validate_candidates(
        cls,
        candidates: list[PredictionCandidate],
    ) -> list[PredictionCandidate]:
        """Check that the candidates are distinct and correctly ranked.

        Args:
            candidates: Candidates with individually validated fields.

        Returns:
            The original list of candidates.

        Raises:
            ValueError: If classes repeat or the ranking is inconsistent.
        """
        class_ids: set[int] = {item.class_id for item in candidates}
        names: set[str] = {item.name for item in candidates}

        if len(class_ids) != TOP_K or len(names) != TOP_K:
            raise ValueError("Классы кандидатов должны быть уникальными")

        ranks: list[int] = [item.rank for item in candidates]
        if ranks != list(range(1, TOP_K + 1)):
            raise ValueError("Позиции кандидатов должны идти по порядку с единицы")

        scores: list[float] = [item.score for item in candidates]
        if scores != sorted(scores, reverse=True):
            raise ValueError("Оценки кандидатов должны идти по убыванию")

        return candidates
