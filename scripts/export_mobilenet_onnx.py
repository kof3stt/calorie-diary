"""Export an optional ONNX graph with built-in normalization, softmax and labels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import onnx
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

ROOT = Path(__file__).resolve().parents[1]


class PortableMobileNet(nn.Module):
    """Convert one RGB uint8 crop to a vector of 123 scores."""

    def __init__(self, path: Path):
        super().__init__()
        self.net = mobilenet_v3_large(weights=None, num_classes=123)
        self.net.load_state_dict(
            torch.load(path, weights_only=True, map_location="cpu"), strict=True
        )
        preset = MobileNet_V3_Large_Weights.IMAGENET1K_V1.transforms()
        self.register_buffer("mean", torch.tensor(preset.mean))
        self.register_buffer("std", torch.tensor(preset.std))

    def forward(self, rgb):
        x = (rgb.float() / 255.0 - self.mean) / self.std
        return self.net(x.permute(2, 0, 1).unsqueeze(0))[0].softmax(dim=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "onnx")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    weights = args.artifacts / "mobilenet_v3_large.pt"
    labels = args.artifacts / "0002_model_classes.csv"
    info = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
    for path, key in [(weights, "weights_sha256"), (labels, "classes_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != info[key]:
            raise ValueError(f"Incorrect checksum for {path.name}")
    with labels.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 123:
        raise ValueError("Expected 123 labels")
    torch.set_num_threads(2)
    model = PortableMobileNet(weights).eval()
    sample = torch.zeros(224, 224, 3, dtype=torch.uint8)
    out = args.out / "mobilenet_v3_large.onnx"
    torch.onnx.export(
        model,
        (sample,),
        out,
        input_names=["rgb"],
        output_names=["probabilities"],
        opset_version=18,
        dynamo=True,
        verbose=False,
        external_data=False,
    )
    graph = onnx.load(out)
    onnx.helper.set_model_props(
        graph,
        {
            "classes": json.dumps(rows, ensure_ascii=False),
            "source_sha256": info["weights_sha256"],
            "input": "EXIF, white, RGB, bilinear short edge 256, center crop 224",
            "output": "softmax over 123 classes in CSV order",
        },
    )
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".sha256").write_text(f"{sha}  {out.name}\n", encoding="ascii")
    print(sha, out)


if __name__ == "__main__":
    main()
