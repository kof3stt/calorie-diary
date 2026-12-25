"""Decode a single image and reproduce the selected model's training transforms."""

from io import BytesIO
from typing import Final

import torch
from PIL import Image, ImageOps
from torchvision.models import (  # type: ignore[import-untyped]
    MobileNet_V3_Large_Weights,
    ResNet18_Weights,
)
from torchvision.transforms import functional as TF  # type: ignore[import-untyped]

from calorie_diary.core.config import ModelName
from calorie_diary.ml.errors import (
    ImageInputError,
    ImageLimitError,
    ModelLoadError,
    UnsupportedImageError,
)

MAX_UPLOAD_BYTES: Final = 10 * 1024 * 1024
MAX_PIXELS: Final = 20_000_000
CNN_MEAN: Final = (0.5567665976791422, 0.5104140509034938, 0.4334736976714213)
CNN_STD: Final = (0.248427908125993, 0.24816842020445345, 0.2713422768453406)


def decode_image(data: bytes, name: ModelName) -> Image.Image:
    """Decode a photograph, respect EXIF orientation and flatten transparency.

    Args:
        data: Encoded image contents, independent of filename and MIME type.
        name: Architecture determining the background color.

    Returns:
        An RGB image detached from the input stream.

    Raises:
        ImageLimitError: The encoded or decoded image is too large.
        UnsupportedImageError: The file type or frame count is unsupported.
        ImageInputError: The contents are empty, corrupt or unrecognizable.
    """
    if not data:
        raise ImageInputError("Empty image")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageLimitError("File is too large")
    try:
        with Image.open(BytesIO(data)) as src:
            if src.width * src.height > MAX_PIXELS:
                raise ImageLimitError("Too many pixels")
            if (
                src.format not in {"JPEG", "PNG", "WEBP"}
                or getattr(src, "n_frames", 1) != 1
            ):
                raise UnsupportedImageError("Unsupported image")
            im = ImageOps.exif_transpose(src).convert("RGBA")
            level = 128 if name == ModelName.CNN else 255
            bg = Image.new("RGBA", im.size, (level, level, level, 255))
            return Image.alpha_composite(bg, im).convert("RGB")
    except (ImageLimitError, UnsupportedImageError):
        raise
    except Image.DecompressionBombError as exc:
        raise ImageLimitError("Too many pixels") from exc
    except (OSError, ValueError, SyntaxError, EOFError, OverflowError) as exc:
        raise ImageInputError("Invalid image") from exc


def preprocess_image(data: bytes, name: ModelName) -> torch.Tensor:
    """Prepare a normalized float32 image of shape [3, 224, 224].

    Args:
        data: Encoded JPEG, PNG or WebP photograph.
        name: Network whose evaluation preprocessing should be applied.

    Returns:
        A CPU tensor without a batch dimension.
    """
    image = decode_image(data, name)
    tensor: torch.Tensor
    if name == ModelName.CNN:
        padded = ImageOps.pad(
            image,
            (224, 224),
            method=Image.Resampling.BILINEAR,
            color=(128, 128, 128),
            centering=(0.5, 0.5),
        )
        tensor = TF.normalize(TF.to_tensor(padded), CNN_MEAN, CNN_STD)
        return tensor

    if name == ModelName.RESNET_18:
        preset = ResNet18_Weights.IMAGENET1K_V1.transforms()
    elif name == ModelName.MOBILENET_V3_LARGE:
        preset = MobileNet_V3_Large_Weights.IMAGENET1K_V1.transforms()
    else:
        raise ModelLoadError(f"Unsupported model: {name}")

    # A one-pixel-wide strip could otherwise expand to billions of pixels.
    edge = preset.resize_size[0]
    if edge * edge * max(image.size) > MAX_PIXELS * min(image.size):
        image = ImageOps.fit(image, (edge, edge), method=Image.Resampling.BILINEAR)
    tensor = preset(image)
    return tensor
