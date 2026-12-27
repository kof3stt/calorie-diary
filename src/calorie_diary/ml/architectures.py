"""Construct and restore classifiers without downloading pretrained weights."""

import torch
from torch import nn
from torchvision.models import (  # type: ignore[import-untyped]
    mobilenet_v3_large,
    resnet18,
)

from calorie_diary.core.config import ModelSettings
from calorie_diary.core.constants import ModelName
from calorie_diary.ml.classes import CLASS_NAMES
from calorie_diary.ml.errors import ModelLoadError


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Apply a convolution with batch normalization and halve spatial dimensions."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class CNN(nn.Module):
    """Reproduce the layer names and ordering of the team's CNN checkpoint."""

    def __init__(self, num_classes: int, dropout: float = 0.2) -> None:
        """Create the feature extractor and the pooled classification head."""
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class scores for each image in the batch."""
        logits: torch.Tensor = self.classifier(self.features(x))
        return logits


def build_model(name: ModelName) -> nn.Module:
    """Build an untrained architecture with one output per ordered class."""
    n = len(CLASS_NAMES)
    network: nn.Module
    if name == ModelName.CNN:
        network = CNN(num_classes=n)
    elif name == ModelName.RESNET_18:
        network = resnet18(weights=None, num_classes=n)
    elif name == ModelName.MOBILENET_V3_LARGE:
        network = mobilenet_v3_large(weights=None, num_classes=n)
    else:
        raise ModelLoadError(f"Unsupported model: {name}")
    return network


def load_model(settings: ModelSettings, device: torch.device) -> nn.Module:
    """Load the selected state dictionary on CPU before moving it to the device.

    Args:
        settings: Configuration specifying an architecture and its checkpoint.
        device: Requested and available inference device.

    Returns:
        A strictly restored network in evaluation mode.

    Raises:
        ModelLoadError: The checkpoint or device could not be used.
    """
    net = build_model(settings.name)
    try:
        state = torch.load(settings.weights_path, map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        return net.to(device).eval()
    except Exception as exc:
        raise ModelLoadError("Could not restore model weights") from exc
