"""Coordinate a single warmed predictor with transactional prediction storage."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from calorie_diary.core.config import ModelSettings
from calorie_diary.ml.classes import CLASS_NAMES
from calorie_diary.ml.errors import ModelLoadError
from calorie_diary.ml.predictor import Predictor
from calorie_diary.schemas.predictions import PredictionResponse, ScoredClass


@dataclass(frozen=True, slots=True)
class ModelState:
    """Expose the selected architecture even when initialization fails."""

    model_name: str
    num_classes: int
    predictor: Predictor | None

    @property
    def inference_ready(self) -> bool:
        """Return whether the predictor completed its warm-up."""
        return self.predictor is not None


def build_model_state(*, settings: ModelSettings, class_names: set[str]) -> ModelState:
    """Validate the database vocabulary before loading the selected weights.

    Args:
        settings: Architecture, device and location of the trained weights.
        class_names: Technical names read from the model_classes table.

    Returns:
        A ready state shared by all requests in one process.

    Raises:
        ModelLoadError: If labels differ or the predictor cannot be initialized.
    """
    labels = set(CLASS_NAMES)
    if len(CLASS_NAMES) != 123 or len(labels) != 123:
        raise ModelLoadError("Expected exactly 123 unique model labels")
    if labels != class_names:
        raise ModelLoadError("Model and database class names differ")
    return ModelState(settings.name.value, len(CLASS_NAMES), Predictor(settings))


class PredictionStore(Protocol):
    """Describe the storage operation provided by the database service."""

    def save_prediction(
        self,
        *,
        user_id: int,
        model_name: str,
        model_version: str | None,
        inference_time_ms: float,
        candidates: Sequence[ScoredClass],
    ) -> PredictionResponse:
        """Persist the prediction and return the committed, ranked candidates."""
        ...


class PredictionService:
    """Run inference before opening the storage transaction."""

    def __init__(self, predictor: Predictor, storage: PredictionStore) -> None:
        """Bind the shared predictor to the current request's storage service."""
        self._predictor = predictor
        self._storage = storage

    def predict_and_save(self, *, user_id: int, data: bytes) -> PredictionResponse:
        """Classify a photo and save its candidates exactly once.

        Args:
            user_id: Internal user ID obtained from the verified access token.
            data: Encoded image bytes from the upload.

        Returns:
            The prediction and three candidates with their database identifiers.
        """
        result = self._predictor.predict(data)
        return self._storage.save_prediction(
            user_id=user_id,
            model_name=result.model_name,
            model_version=None,
            inference_time_ms=result.inference_time_ms,
            candidates=result.candidates,
        )
