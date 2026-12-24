"""Use the self-contained MobileNet ONNX model without PyTorch."""

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODEL = Path(__file__).with_name("mobilenet_v3_large.onnx")
LIMIT = 10 * 1024 * 1024


def crop(data: bytes) -> np.ndarray:
    """Reproduce torchvision's ImageNet V1 geometry on a single photo."""
    if not data or len(data) > LIMIT:
        raise ValueError("Expected a non-empty image of at most 10 MiB")
    with Image.open(BytesIO(data)) as source:
        if (
            source.format not in {"JPEG", "PNG", "WEBP"}
            or getattr(source, "n_frames", 1) != 1
            or source.width * source.height > 20_000_000
            or max(source.size) > 32 * min(source.size)
        ):
            raise ValueError("Invalid format, dimensions or frame count")
        image = ImageOps.exif_transpose(source).convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(white, image).convert("RGB")
    w, h = image.size
    short = min(w, h)
    w, h = 256 * w // short, 256 * h // short
    image = image.resize((w, h), Image.Resampling.BILINEAR)
    left, top = round((w - 224) / 2), round((h - 224) / 2)
    return np.asarray(image.crop((left, top, left + 224, top + 224)))


class Predictor:
    """Load the model and its embedded labels once per process."""

    def __init__(self, path: Path = MODEL) -> None:
        raw = path.read_bytes()
        expected = path.with_suffix(".sha256").read_text(encoding="ascii").split()[0]
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unexpected ONNX checksum")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.net = ort.InferenceSession(
            raw, sess_options=options, providers=["CPUExecutionProvider"]
        )
        meta = self.net.get_modelmeta().custom_metadata_map
        self.labels = json.loads(meta["classes"])
        if len(self.labels) != 123:
            raise ValueError("Expected 123 labels")

    def predict(self, data: bytes) -> list[dict]:
        """Return the three most likely classes, ordered by probability."""
        scores = self.net.run(["probabilities"], {"rgb": crop(data)})[0]
        if scores.shape != (123,) or not np.isfinite(scores).all():
            raise RuntimeError("Invalid output")
        order = np.argsort(-scores, kind="stable")[:3]
        return [dict(self.labels[i], score=float(scores[i])) for i in order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    try:
        with args.image.open("rb") as stream:
            result = Predictor().predict(stream.read(LIMIT + 1))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    sys.stdout.buffer.write((payload + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
