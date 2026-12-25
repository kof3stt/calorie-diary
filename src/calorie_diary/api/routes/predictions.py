"""Accept a single authenticated photo and return a stored prediction."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile

from calorie_diary.api.dependencies import (
    PredictionServiceProtocol,
    get_current_user_id,
    get_prediction_service,
)
from calorie_diary.ml.errors import ImageInputError, ImageLimitError
from calorie_diary.ml.preprocessing import MAX_UPLOAD_BYTES
from calorie_diary.schemas.predictions import PredictionResponse

router = APIRouter(tags=["Predictions"])


def read_image_bytes(file: UploadFile) -> bytes:
    """Read at most one byte beyond the upload limit.

    Raises:
        ImageInputError: If the upload is empty or cannot be read.
        ImageLimitError: If the file exceeds the permitted size.
    """
    try:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
    except OSError as exc:
        raise ImageInputError("Cannot read upload") from exc
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageLimitError("File is too large")
    if not data:
        raise ImageInputError("Empty file")
    return data


@router.post(
    "/forward",
    status_code=200,
    summary="Распознать продукт",
    description="Сохраняет прогноз и возвращает три наиболее вероятных класса.",
    responses={
        400: {"description": "Пустой или повреждённый снимок"},
        401: {"description": "Требуется действующий токен"},
        413: {"description": "Превышен размер файла или изображения"},
        415: {"description": "Нужен однокадровый JPEG, PNG или WebP"},
        500: {"description": "Не удалось сформировать прогноз"},
        503: {"description": "Модель или хранилище недоступны"},
    },
)
def forward(
    file: Annotated[UploadFile, File(description="Фотография одного продукта")],
    user_id: Annotated[int, Depends(get_current_user_id)],
    service: Annotated[PredictionServiceProtocol, Depends(get_prediction_service)],
) -> PredictionResponse:
    """Classify the uploaded file on behalf of the authenticated user."""
    return service.predict_and_save(user_id=user_id, data=read_image_bytes(file))
