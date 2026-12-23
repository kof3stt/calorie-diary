"""Define application settings and supported inference options."""

from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Final

from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelName(StrEnum):
    """Enumerate supported neural network architectures."""

    CNN = "CNN"
    RESNET_18 = "ResNet-18"
    MOBILENET_V3_SMALL = "MobileNet-v3-Small"
    MOBILENET_V3_LARGE = "MobileNet-v3-Large"


class ModelDevice(StrEnum):
    """Enumerate supported inference devices."""

    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


MODEL_FILENAMES: Final[dict[ModelName, str]] = {
    ModelName.CNN: "cnn.pt",
    ModelName.RESNET_18: "resnet18.pt",
    ModelName.MOBILENET_V3_SMALL: "mobilenet_v3_small.pt",
    ModelName.MOBILENET_V3_LARGE: "mobilenet_v3_large.pt",
}


class Settings(BaseSettings):
    """Configure the FastAPI application and model inference.

    Attributes:
        app_name: Application title displayed in the API documentation.
        app_version: Version of the FastAPI application.
        model_name: Neural network architecture selected for inference.
        model_dir: Directory containing model checkpoints.
        model_device: Device requested for inference.
    """

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    app_name: str = "Дневник калорий"
    app_version: str = "0.1.0"
    model_name: ModelName = ModelName.CNN
    model_dir: Path = Path("artifacts")
    model_device: ModelDevice = ModelDevice.CPU

    @property
    def model_path(self) -> Path:
        """Build the checkpoint path for the selected architecture.

        Returns:
            Path to the selected model checkpoint.
        """
        return self.model_dir / MODEL_FILENAMES[self.model_name]


settings: Settings = Settings()
