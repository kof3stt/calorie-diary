"""Validate and store classification results."""

from collections.abc import Sequence
from math import isfinite

from pydantic import ValidationError
from sqlalchemy.orm import Session

from calorie_diary.core.constants import ModelName
from calorie_diary.db.repositories.model_classes import ModelClassRepository
from calorie_diary.db.repositories.predictions import PredictionRepository
from calorie_diary.schemas.predictions import (
    TOP_K,
    PredictionCandidate,
    PredictionResponse,
    ScoredClass,
)
from calorie_diary.services.errors import InvalidPredictionError, UnknownModelClassError


class PredictionStorageService:
    """Save classification results in a single transaction."""

    def __init__(self, session: Session) -> None:
        """Initialize the service and its repositories.

        Args:
            session: Database session with no active transaction.
        """
        self._session = session
        self._classes = ModelClassRepository(session)
        self._predictions = PredictionRepository(session)

    def save_prediction(
        self,
        *,
        user_id: int,
        model_name: str,
        model_version: str | None,
        inference_time_ms: float,
        candidates: Sequence[ScoredClass],
    ) -> PredictionResponse:
        """Validate, persist, and return a recognition result.

        Args:
            user_id: Internal identifier of the user who requested recognition.
            model_name: Name of the model used for inference.
            model_version: Version of the model weights, currently None.
            inference_time_ms: Inference duration in milliseconds.
            candidates: Ranked results in descending score order.

        Returns:
            The stored prediction with database class identifiers.

        Raises:
            InvalidPredictionError: If the input or output violates the contract.
            UnknownModelClassError: If a candidate label is absent from the database.
        """
        if user_id <= 0:
            raise InvalidPredictionError("User ID must be positive.")
        if model_name not in ModelName:
            raise InvalidPredictionError("Unsupported model name.")
        if model_version is not None:
            raise InvalidPredictionError("New predictions must have no model version.")
        if not isfinite(inference_time_ms) or inference_time_ms < 0:
            raise InvalidPredictionError(
                "Inference time must be finite and nonnegative."
            )

        names = [item.name for item in candidates]
        if len(names) != TOP_K or len(set(names)) != TOP_K or not all(names):
            raise InvalidPredictionError(f"Expected {TOP_K} distinct candidate names.")

        scores = [item.score for item in candidates]
        if any(not isfinite(score) or not 0 <= score <= 1 for score in scores):
            raise InvalidPredictionError(
                "Candidate scores must be finite and in [0, 1]."
            )
        if scores != sorted(scores, reverse=True):
            raise InvalidPredictionError("Candidate scores must be non-increasing.")

        with self._session.begin():
            classes = self._classes.get_by_names(names)
            missing_names = set(names).difference(classes)
            if missing_names:
                raise UnknownModelClassError(missing_names)

            try:
                enriched = [
                    PredictionCandidate(
                        class_id=classes[item.name].id,
                        name=item.name,
                        name_ru=classes[item.name].name_ru,
                        rank=rank,
                        score=item.score,
                    )
                    for rank, item in enumerate(candidates, start=1)
                ]
                prediction = self._predictions.add(
                    user_id=user_id,
                    model_name=model_name,
                    model_version=model_version,
                    inference_time_ms=inference_time_ms,
                    candidates=enriched,
                )
                response = PredictionResponse(
                    prediction_id=prediction.id,
                    model_name=prediction.model_name,
                    model_version=prediction.model_version,
                    candidates=enriched,
                )
            except ValidationError as error:
                raise InvalidPredictionError("Invalid prediction response.") from error

        return response
