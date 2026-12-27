"""Issue access tokens for Telegram users through the trusted bot."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.orm import Session

from calorie_diary.api.dependencies import get_session, require_bot_api_key
from calorie_diary.core.config import get_settings
from calorie_diary.core.security import create_access_token
from calorie_diary.db.repositories.users import UserRepository
from calorie_diary.schemas.auth import TokenRequest, TokenResponse

router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post(
    "/token",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_bot_api_key)],
    summary="Получить токен доступа",
    description=(
        "Регистрирует пользователя Telegram или обновляет его профиль. "
        "После сохранения профиля возвращает JWT и срок его действия в секундах."
    ),
    responses={
        401: {"description": "Отсутствует или недействителен ключ бота"},
        503: {"description": "База данных недоступна"},
    },
)
def issue_token(
    profile: TokenRequest,
    response: Response,
    session: Annotated[Session, Depends(get_session)],
) -> TokenResponse:
    """Save the Telegram profile and issue a JWT after a successful commit.

    Args:
        profile: Current Telegram profile supplied by the authenticated bot.
        response: HTTP response used to disable caching of the token.
        session: Database session for the current request.

    Returns:
        A signed access token, its type and its lifetime in seconds.

    Raises:
        SQLAlchemyError: If saving or committing the profile fails.
    """
    with session.begin():
        user = UserRepository(session).upsert_from_telegram(profile)
        user_id = user.id

    jwt_settings = get_settings().jwt
    access_token = create_access_token(user_id=user_id, settings=jwt_settings)

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

    return TokenResponse(
        access_token=access_token,
        expires_in=jwt_settings.ttl_seconds,
    )
