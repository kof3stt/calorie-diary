"""Exercise the inference contract without a database, network or GPU."""

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from PIL import Image

from calorie_diary.core.config import ModelSettings
from calorie_diary.core.constants import ModelDevice, ModelName
from calorie_diary.ml import predictor, preprocessing
from calorie_diary.ml.architectures import CNN, build_model, load_model
from calorie_diary.ml.classes import CLASS_NAMES
from calorie_diary.ml.errors import (
    ImageInputError,
    ImageLimitError,
    InferenceError,
    ModelLoadError,
    UnsupportedImageError,
)
from calorie_diary.ml.predictor import (
    Predictor,
    resolve_device,
    select_top_classes,
    synchronize_device,
)
from calorie_diary.ml.preprocessing import (
    CNN_MEAN,
    CNN_STD,
    MAX_UPLOAD_BYTES,
    decode_image,
    preprocess_image,
)

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def _cnn_config(folder: Path = ARTIFACTS) -> ModelSettings:
    return ModelSettings(name=ModelName.CNN, device=ModelDevice.CPU, dir=folder)


def _encode(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def test_cnn_checkpoint_loads_strictly_and_warms_up() -> None:
    """Load and warm up the committed CNN weights."""
    model = Predictor(_cnn_config())
    assert isinstance(model.model, CNN)
    assert not model.model.training
    assert model.device == torch.device("cpu")
    assert model.model.state_dict()["classifier.3.weight"].shape == (123, 256)


@pytest.mark.parametrize(
    ("name", "key", "width"),
    [
        (ModelName.RESNET_18, "fc.weight", 512),
        (ModelName.MOBILENET_V3_LARGE, "classifier.3.weight", 1280),
    ],
)
def test_torchvision_builders_are_offline(
    name: ModelName, key: str, width: int
) -> None:
    """Build supported architectures without downloading weights."""
    with patch("torchvision.models._api.load_state_dict_from_url") as download:
        model = build_model(name)
    download.assert_not_called()
    assert model.state_dict()[key].shape == (len(CLASS_NAMES), width)


def test_missing_or_wrong_checkpoint_is_not_substituted(tmp_path: Path) -> None:
    """Reject missing or incompatible trained weights."""
    config = _cnn_config(tmp_path)
    with pytest.raises(ModelLoadError) as missing:
        load_model(config, torch.device("cpu"))
    assert isinstance(missing.value.__cause__, FileNotFoundError)
    torch.save({"wrong": torch.zeros(1)}, config.weights_path)
    with pytest.raises(ModelLoadError) as invalid:
        load_model(config, torch.device("cpu"))
    assert isinstance(invalid.value.__cause__, RuntimeError)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_single_frame_image_formats(fmt: str) -> None:
    """Accept supported single-frame image formats."""
    data = _encode(Image.new("RGB", (20, 10), "red"), fmt)
    image = decode_image(data, ModelName.CNN)
    assert image.mode == "RGB"
    assert image.size == (20, 10)


def test_exif_and_transparent_background() -> None:
    """Apply the EXIF orientation and model-specific background."""
    image = Image.new("RGBA", (20, 10), (20, 10, 9, 0))
    exif = Image.Exif()
    exif[274] = 6
    buffer = BytesIO()
    image.save(buffer, format="PNG", exif=exif)
    for name in ModelName:
        result = decode_image(buffer.getvalue(), name)
        assert result.size == (10, 20)
        level = 128 if name == ModelName.CNN else 255
        assert result.getpixel((0, 0)) == (level,) * 3


def test_preprocessing_preserves_cnn_padding_and_v1_center_crop() -> None:
    """Check the model-specific training transforms."""
    data = _encode(Image.new("RGB", (40, 20), "red"))
    cnn = preprocess_image(data, ModelName.CNN)
    assert cnn.dtype == torch.float32 and cnn.shape == (3, 224, 224)
    gray = (128 / 255 - torch.tensor(CNN_MEAN)) / torch.tensor(CNN_STD)
    torch.testing.assert_close(cnn[:, 0, 0], gray)
    mobile = preprocess_image(data, ModelName.MOBILENET_V3_LARGE)
    assert mobile.dtype == torch.float32 and mobile.shape == cnn.shape
    torch.testing.assert_close(mobile, preprocess_image(data, ModelName.RESNET_18))
    expected = torch.tensor([(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225])
    torch.testing.assert_close(mobile[:, 0, 0], expected)


def test_decode_rejects_invalid_images() -> None:
    """Reject invalid and unsupported image formats."""
    for data in (b"", b"bad file", b"\x89PNG\r\n\x1a\n"):
        with pytest.raises(ImageInputError):
            decode_image(data, ModelName.CNN)
    image = Image.new("RGB", (2, 2))
    with pytest.raises(UnsupportedImageError):
        decode_image(_encode(image, "GIF"), ModelName.CNN)
    frames = BytesIO()
    image.save(
        frames,
        format="PNG",
        save_all=True,
        append_images=[Image.new("RGB", (2, 2), "red")],
    )
    with pytest.raises(UnsupportedImageError):
        decode_image(frames.getvalue(), ModelName.CNN)


def test_size_limits_are_checked_before_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce byte and pixel limits before inference."""
    with pytest.raises(ImageLimitError):
        decode_image(bytes(MAX_UPLOAD_BYTES + 1), ModelName.CNN)
    monkeypatch.setattr(preprocessing, "MAX_PIXELS", 100)
    for width in (10, 11):
        data = _encode(Image.new("RGB", (width, 10)))
        if width == 10:
            assert decode_image(data, ModelName.CNN).size == (10, 10)
        else:
            with pytest.raises(ImageLimitError):
                decode_image(data, ModelName.CNN)
    with patch.object(Image, "open", side_effect=Image.DecompressionBombError):
        with pytest.raises(ImageLimitError):
            decode_image(b"data", ModelName.CNN)


def test_equal_logits_follow_class_order_and_preserve_full_softmax() -> None:
    """Resolve ties consistently and preserve full softmax scores."""
    assert len(set(CLASS_NAMES)) == len(CLASS_NAMES) == 123
    candidates = select_top_classes(torch.zeros(1, 123), CLASS_NAMES)
    assert tuple(c.name for c in candidates) == CLASS_NAMES[:3]
    assert all(c.score == pytest.approx(1 / 123) for c in candidates)


def test_malformed_scores_fail_without_predictions() -> None:
    """Reject malformed or non-finite classifier output."""
    for logits in (
        torch.zeros(1, 1, 123),
        torch.zeros(1, 122),
        torch.full((1, 123), torch.nan),
        torch.full((1, 123), torch.inf),
        torch.full((1, 123), 1e100, dtype=torch.float64),
    ):
        with pytest.raises(InferenceError):
            select_top_classes(logits, CLASS_NAMES)


def test_accelerators_must_be_available_and_are_synchronized() -> None:
    """Require requested accelerators and synchronize device timing."""
    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(ModelLoadError):
            resolve_device(ModelDevice.CUDA)
    with patch("torch.backends.mps.is_available", return_value=False):
        with pytest.raises(ModelLoadError):
            resolve_device(ModelDevice.MPS)
    with (
        patch("torch.cuda.synchronize") as cuda,
        patch("torch.mps.synchronize") as mps,
    ):
        synchronize_device(torch.device("cpu"))
        cuda.assert_not_called()
        mps.assert_not_called()
        synchronize_device(torch.device("cuda"))
        synchronize_device(torch.device("mps"))
        cuda.assert_called_once_with(torch.device("cuda"))
        mps.assert_called_once_with()


def test_predictor_times_only_the_forward_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Measure only the synchronized model forward step."""
    calls: list[str] = []
    ticks = iter([10, 1_234_577])

    def run(batch: torch.Tensor) -> torch.Tensor:
        assert torch.is_inference_mode_enabled()
        assert batch.shape == (1, 3, 224, 224)
        calls.append("model")
        return torch.zeros(1, 123)

    def timestamp() -> int:
        calls.append("clock")
        return next(ticks)

    monkeypatch.setattr(predictor, "load_model", Mock(return_value=run))
    monkeypatch.setattr(predictor, "perf_counter_ns", timestamp)
    monkeypatch.setattr(predictor, "synchronize_device", lambda _: calls.append("sync"))
    engine = Predictor(_cnn_config())
    assert calls == ["model"]
    calls.clear()
    result = engine.predict(_encode(Image.new("RGB", (4, 4))))
    assert calls == ["sync", "clock", "model", "sync", "clock"]
    assert result.model_name == "CNN"
    assert result.inference_time_ms == pytest.approx(1.234567)
    assert tuple(c.name for c in result.candidates) == CLASS_NAMES[:3]


def test_startup_input_and_forward_failures_are_distinct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Separate model startup, decoding and inference failures."""
    network = Mock(side_effect=[RuntimeError(), torch.zeros(1, 123), RuntimeError()])
    monkeypatch.setattr(predictor, "load_model", Mock(return_value=network))
    with pytest.raises(ModelLoadError):
        Predictor(_cnn_config())
    engine = Predictor(_cnn_config())
    with pytest.raises(ImageInputError):
        engine.predict(b"")
    with pytest.raises(InferenceError) as error:
        engine.predict(_encode(Image.new("RGB", (8, 8))))
    assert isinstance(error.value.__cause__, RuntimeError)
    assert network.call_count == 3
