"""Exercise TZ1 independently of the coordinator's lifespan and database branch."""

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, UploadFile
from fastapi.testclient import TestClient

from calorie_diary.api.dependencies import get_prediction_service
from calorie_diary.api.routes import predictions, system
from calorie_diary.core.config import ModelSettings, get_settings
from calorie_diary.core.constants import ModelDevice, ModelName
from calorie_diary.core.security import create_access_token
from calorie_diary.ml.classes import CLASS_NAMES
from calorie_diary.ml.errors import (
    ImageInputError,
    ImageLimitError,
    InferenceError,
    ModelLoadError,
)
from calorie_diary.ml.predictor import InferenceResult, Predictor
from calorie_diary.ml.preprocessing import MAX_UPLOAD_BYTES
from calorie_diary.schemas.predictions import (
    PredictionCandidate,
    PredictionResponse,
    ScoredClass,
)
from calorie_diary.services.predictions import (
    ModelState,
    PredictionService,
    PredictionStore,
    build_model_state,
)


def test_state_requires_exact_vocabulary_then_warms_up() -> None:
    """Check both mismatched names and the actual CNN checkpoint on CPU."""
    config = ModelSettings(
        name=ModelName.CNN,
        device=ModelDevice.CPU,
        dir=Path(__file__).resolve().parents[1] / "artifacts",
    )
    names = set(CLASS_NAMES)
    with pytest.raises(ModelLoadError):
        build_model_state(
            settings=config, class_names=(names - {CLASS_NAMES[0]}) | {"extra"}
        )
    state = build_model_state(settings=config, class_names=names)
    assert state.inference_ready and state.model_name == "CNN"
    assert state.num_classes == len(names) == 123


def test_info_reports_state_without_accessing_model_or_storage() -> None:
    """Report current model readiness and describe the service."""
    app = FastAPI()
    app.include_router(system.router)
    predictor = Mock(spec=Predictor)
    with TestClient(app) as client:
        assert client.get("/info").status_code == 503
        for value in (None, predictor):
            app.state.model_state = ModelState("MobileNet-v3-Large", 123, value)
            response = client.get("/info")
            assert response.status_code == 200
            body = response.json()
            assert body["description"]
            assert body["model_name"] == "MobileNet-v3-Large"
            assert body["inference_ready"] is (value is not None)
            assert body["model_version"] is None and body["num_classes"] == 123
    assert not predictor.mock_calls


def test_upload_checks_the_actual_byte_count() -> None:
    """Reject empty and excessively large uploads."""
    with pytest.raises(ImageInputError):
        predictions.read_image_bytes(UploadFile(BytesIO()))
    valid = b"x" * MAX_UPLOAD_BYTES
    assert predictions.read_image_bytes(UploadFile(BytesIO(valid))) == valid
    stream = BytesIO(valid + b"extra")
    with pytest.raises(ImageLimitError):
        predictions.read_image_bytes(UploadFile(stream))
    assert stream.tell() == MAX_UPLOAD_BYTES + 1


def test_forward_uses_signed_subject_and_only_stores_valid_results() -> None:
    """Validate multipart and JWT handling, then check the storage arguments."""
    predictor = Mock(spec=Predictor)
    storage = Mock(spec=PredictionStore)
    candidates = tuple(
        ScoredClass(name=name, score=score)
        for name, score in (("cheese", 0.5), ("butter", 0.3), ("bread", 0.1))
    )
    predictor.predict.return_value = InferenceResult("CNN", 5.4321, candidates)
    saved = PredictionResponse(
        prediction_id=999,
        model_name="CNN",
        model_version=None,
        candidates=[
            PredictionCandidate(
                **item.model_dump(), name_ru=ru, class_id=100 + i, rank=i
            )
            for i, (item, ru) in enumerate(
                zip(candidates, ("Сыр", "Масло", "Хлеб"), strict=True), start=1
            )
        ],
    )
    storage.save_prediction.return_value = saved
    app = FastAPI()
    app.include_router(predictions.router)
    app.dependency_overrides[get_prediction_service] = lambda: PredictionService(
        predictor, storage
    )
    files = {"file": ("name.png", b"input", "application/octet-stream")}
    token = create_access_token(user_id=73, settings=get_settings().jwt)
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        for auth in ({}, {"Authorization": "Bearer invalid"}):
            r = client.post("/forward", files=files, headers=auth)
            assert r.status_code == 401
        for form in ({}, {"file": "not an upload"}):
            r = client.post("/forward", data=form, headers=headers)
            assert r.status_code == 422
        predictor.predict.assert_not_called()
        storage.save_prediction.assert_not_called()
        r = client.post(
            "/forward?user_id=8", headers=headers, files=files, data={"user_id": "9"}
        )
        assert r.status_code == 200
        assert r.json() == saved.model_dump()
    predictor.predict.assert_called_once_with(b"input")
    storage.save_prediction.assert_called_once_with(
        user_id=73,
        model_name="CNN",
        model_version=None,
        inference_time_ms=5.4321,
        candidates=candidates,
    )


def test_failed_prediction_is_not_stored_and_failed_write_is_not_retried() -> None:
    """Keep failed inference out of storage and do not retry failed writes."""
    predictor = Mock(spec=Predictor)
    storage = Mock(spec=PredictionStore)
    service = PredictionService(predictor, storage)
    predictor.predict.side_effect = InferenceError("failed forward pass")
    with pytest.raises(InferenceError):
        service.predict_and_save(user_id=1, data=b"img")
    storage.save_prediction.assert_not_called()
    predictor.predict.side_effect = None
    storage.save_prediction.side_effect = RuntimeError("commit failed")
    with pytest.raises(RuntimeError, match="commit failed"):
        service.predict_and_save(user_id=1, data=b"img")
    storage.save_prediction.assert_called_once()
