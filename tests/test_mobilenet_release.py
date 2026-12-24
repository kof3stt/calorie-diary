"""Check the model handoff without a GPU, network, database or dataset."""

import csv
import hashlib
import json
from pathlib import Path

import torch
from torchvision.models import mobilenet_v3_large  # type: ignore[import-untyped]

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
WEIGHTS = ARTIFACTS / "mobilenet_v3_large.pt"
LABELS = ARTIFACTS / "0002_model_classes.csv"


def test_release_files_match() -> None:
    """Verify both binary weights and the exact label order before loading."""
    report = json.loads(WEIGHTS.with_suffix(".json").read_text(encoding="utf-8"))
    for source, field in [(WEIGHTS, "weights_sha256"), (LABELS, "classes_sha256")]:
        with source.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == report[field]
    with LABELS.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = [row["name"] for row in rows]
    assert len(names) == report["num_classes"] == 123
    assert names == sorted(set(names))
    assert all(row["name_ru"] for row in rows)


def test_release_loads_without_imagenet() -> None:
    """Restore the full state and exercise the 123-way classifier on CPU."""
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    assert state["classifier.3.weight"].shape == (123, 1280)
    assert all(isinstance(value, torch.Tensor) for value in state.values())
    model = mobilenet_v3_large(weights=None, num_classes=123)
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 224, 224))
    assert output.shape == (1, 123)
    assert torch.isfinite(output).all()
