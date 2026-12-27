"""Run one reusable, warmed classifier per application process."""

from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns

import torch

from calorie_diary.core.config import ModelSettings
from calorie_diary.core.constants import ModelDevice
from calorie_diary.ml.architectures import load_model
from calorie_diary.ml.classes import CLASS_NAMES
from calorie_diary.ml.errors import InferenceError, ModelLoadError
from calorie_diary.ml.preprocessing import preprocess_image
from calorie_diary.schemas.predictions import TOP_K, ScoredClass


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Record a model prediction before storage resolves class IDs.

    Attributes:
        model_name: Configured model name.
        inference_time_ms: Forward-pass duration, excluding all preprocessing.
        candidates: Three class labels and their full-softmax probabilities.
    """

    model_name: str
    inference_time_ms: float
    candidates: tuple[ScoredClass, ...]


def resolve_device(name: ModelDevice) -> torch.device:
    """Require the configured device, without silently falling back to CPU."""
    if name == ModelDevice.CUDA and not torch.cuda.is_available():
        raise ModelLoadError("CUDA unavailable")
    if name == ModelDevice.MPS and not torch.backends.mps.is_available():
        raise ModelLoadError("MPS unavailable")
    return torch.device(name.value)


def synchronize_device(device: torch.device) -> None:
    """Wait for outstanding accelerator work at either end of the timer."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def select_top_classes(
    logits: torch.Tensor, labels: tuple[str, ...]
) -> tuple[ScoredClass, ...]:
    """Rank probabilities over all classes and resolve ties by output index.

    Args:
        logits: Raw, finite output of a single-image forward pass.
        labels: The ordered sequence of output labels.

    Returns:
        The highest scoring classes with original, unrounded probabilities.

    Raises:
        InferenceError: The model output is malformed or not finite.
    """
    if len(labels) < TOP_K or logits.shape != (1, len(labels)):
        raise InferenceError("Unexpected logits shape")
    if not torch.isfinite(logits).all().item():
        raise InferenceError("Non-finite logits")
    scores = logits[0].to(device="cpu", dtype=torch.float32).softmax(dim=0)
    if not torch.isfinite(scores).all().item():
        raise InferenceError("Non-finite probabilities")
    order = torch.argsort(scores, descending=True, stable=True)[:TOP_K]
    return tuple(
        ScoredClass(name=labels[i], score=float(scores[i].item()))
        for i in order.tolist()
    )


class Predictor:
    """Load and warm up the selected model once, then serialize its forward passes."""

    def __init__(self, settings: ModelSettings) -> None:
        """Prepare the network and reject a failed warm-up at startup."""
        self.name = settings.name
        self.lock = Lock()
        try:
            self.device = resolve_device(settings.device)
            self.model = load_model(settings, self.device)
            self.warmup()
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError("Model initialization failed") from exc

    def warmup(self) -> None:
        """Exercise the full inference path without recording a prediction."""
        with torch.inference_mode():
            x = torch.zeros(1, 3, 224, 224, device=self.device)
            select_top_classes(self.model(x), CLASS_NAMES)

    def predict(self, data: bytes) -> InferenceResult:
        """Classify an image, timing only the synchronized forward pass.

        Args:
            data: Raw bytes of one photograph.

        Returns:
            Predictions in descending score order and elapsed milliseconds.

        Raises:
            InferenceError: Device transfer, evaluation or ranking failed.
        """
        x = preprocess_image(data, self.name)
        try:
            with self.lock, torch.inference_mode():
                batch = x.unsqueeze(0).to(self.device)
                synchronize_device(self.device)
                start = perf_counter_ns()
                logits = self.model(batch)
                synchronize_device(self.device)
                elapsed_ms = (perf_counter_ns() - start) / 1_000_000
                top = select_top_classes(logits, CLASS_NAMES)
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError("Image inference failed") from exc
        return InferenceResult(self.name.value, elapsed_ms, top)
