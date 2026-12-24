"""Run the Calorie Diary MobileNet-v3-Large classifier on one photo, offline."""

import argparse
import csv
import hashlib
import json
import sys
from io import BytesIO, StringIO
from pathlib import Path
from typing import TypedDict

import torch
from PIL import Image, ImageOps
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
NUM_CLASSES = 123


class Candidate(TypedDict):
    """A model class and its probability among all 123 classes."""

    name: str
    name_ru: str
    score: float


def _verified(path: Path, digest: str) -> bytes:
    """Read the exact bytes covered by the manifest."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def _decode(data: bytes) -> Image.Image:
    """Decode a single photo, correct EXIF orientation and flatten onto white."""
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Expected a non-empty image of at most 10 MiB")
    try:
        with Image.open(BytesIO(data)) as src:
            if src.width * src.height > MAX_PIXELS:
                raise ValueError("Image exceeds 20 million pixels")
            if max(src.size) > 32 * min(src.size):
                raise ValueError("Image is too narrow for a safe center crop")
            if (
                src.format not in {"JPEG", "PNG", "WEBP"}
                or getattr(src, "n_frames", 1) != 1
            ):
                raise ValueError("Expected a single-frame JPEG, PNG or WebP")
            rgba = ImageOps.exif_transpose(src).convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            return Image.alpha_composite(white, rgba).convert("RGB")
    except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("Invalid or oversized image") from exc


class MobileNetPredictor:
    """Reusable CPU classifier. Load it once per process."""

    def __init__(self, artifacts: Path = ARTIFACTS) -> None:
        """Load a verified release without downloading ImageNet weights.

        Args:
            artifacts: Directory containing the JSON manifest, CSV and .pt file.
        """
        manifest = json.loads(
            (artifacts / "mobilenet_v3_large.json").read_text(encoding="utf-8")
        )
        labels = _verified(
            artifacts / "0002_model_classes.csv", manifest["classes_sha256"]
        )
        self.classes = list(csv.DictReader(StringIO(labels.decode("utf-8-sig"))))
        names = [row["name"] for row in self.classes]
        if (
            len(names) != NUM_CLASSES
            or names != sorted(set(names))
            or any(not row["name"] or not row["name_ru"] for row in self.classes)
        ):
            raise ValueError("Expected 123 unique, ordered classes with translations")

        weights = _verified(
            artifacts / "mobilenet_v3_large.pt", manifest["weights_sha256"]
        )
        state = torch.load(BytesIO(weights), map_location="cpu", weights_only=True)
        self.model = mobilenet_v3_large(weights=None, num_classes=NUM_CLASSES)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.transform = MobileNet_V3_Large_Weights.IMAGENET1K_V1.transforms()
        self._top_three(torch.zeros(1, 3, 224, 224))

    @torch.inference_mode()
    def _top_three(self, batch: torch.Tensor) -> list[Candidate]:
        """Rank probabilities with ties resolved by class order."""
        logits = self.model(batch)
        if logits.shape != (1, NUM_CLASSES) or not torch.isfinite(logits).all():
            raise RuntimeError("Invalid MobileNet logits")
        scores = logits[0].float().softmax(dim=0)
        if not torch.isfinite(scores).all():
            raise RuntimeError("Invalid MobileNet probabilities")
        order = torch.argsort(scores, descending=True, stable=True)[:3]
        return [
            Candidate(
                name=self.classes[i]["name"],
                name_ru=self.classes[i]["name_ru"],
                score=scores[i].item(),
            )
            for i in order.tolist()
        ]

    def predict(self, image_bytes: bytes) -> list[Candidate]:
        """Identify the three most likely classes in a photo.

        Args:
            image_bytes: Encoded JPEG, PNG or WebP data.

        Returns:
            Three candidates in descending score order.
        """
        return self._top_three(self.transform(_decode(image_bytes)).unsqueeze(0))


def main() -> None:
    """Print the top three candidates as UTF-8 JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    try:
        with args.image.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
        result = MobileNetPredictor(args.artifacts).predict(data)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    sys.stdout.buffer.write((payload + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
