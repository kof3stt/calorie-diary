"""Provide database access to Telegram user profiles."""

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from calorie_diary.db.models import User
from calorie_diary.schemas.auth import TokenRequest


class UserRepository:
    """Read and update users through the caller's database session."""

    def __init__(self, session: Session) -> None:
        """Initialize the repository.

        Args:
            session: Database session managed by the caller.
        """
        self._session = session

    def get_by_id(self, user_id: int) -> User | None:
        """Find a user by internal database ID.

        Args:
            user_id: Internal primary key of the user.

        Returns:
            The matching user, or None if the user does not exist.
        """
        return self._session.get(User, user_id)

    def get_by_telegram_id(self, telegram_id: int) -> User | None:
        """Find a user by Telegram ID.

        Args:
            telegram_id: Identifier received from Telegram.

        Returns:
            The matching user, or None if the user does not exist.
        """
        statement = select(User).where(User.telegram_id == telegram_id)
        return self._session.execute(statement).scalar_one_or_none()

    def upsert_from_telegram(self, profile: TokenRequest) -> User:
        """Insert a Telegram user or refresh their existing profile.

        Args:
            profile: Validated and current Telegram profile.

        Returns:
            The stored user with the latest profile values.
        """
        statement = insert(User).values(**profile.model_dump())
        upsert = statement.on_conflict_do_update(
            index_elements=[User.telegram_id],
            set_={
                "first_name": statement.excluded.first_name,
                "last_name": statement.excluded.last_name,
                "username": statement.excluded.username,
            },
        ).returning(User)

        return self._session.scalars(
            upsert, execution_options={"populate_existing": True}
        ).one()
