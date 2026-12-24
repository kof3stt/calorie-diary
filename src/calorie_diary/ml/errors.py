"""Domain exceptions raised while loading models and processing photographs."""


class ImageInputError(ValueError):
    """The upload is empty, damaged or cannot be decoded."""


class ImageLimitError(ValueError):
    """The file or its decoded image exceeds the application's size limit."""


class UnsupportedImageError(ValueError):
    """The upload contains multiple frames or an unsupported image format."""


class ModelLoadError(RuntimeError):
    """The configured device, weights or model cannot be initialized."""


class InferenceError(RuntimeError):
    """The active model failed to produce a valid prediction."""
