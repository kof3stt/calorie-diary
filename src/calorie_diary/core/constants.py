"""Define the JWT algorithm, supported models, devices and weight filenames."""

from enum import StrEnum
from typing import Final

JWT_ALGORITHM: Final[str] = "HS256"


class ModelName(StrEnum):
    """Enumerate supported neural network architectures."""

    CNN = "CNN"
    RESNET_18 = "ResNet-18"
    MOBILENET_V3_LARGE = "MobileNet-v3-Large"


class ModelDevice(StrEnum):
    """Enumerate supported inference devices."""

    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


MODEL_FILENAMES: Final[dict[ModelName, str]] = {
    ModelName.CNN: "cnn.pt",
    ModelName.RESNET_18: "resnet18.pt",
    ModelName.MOBILENET_V3_LARGE: "mobilenet_v3_large.pt",
}
