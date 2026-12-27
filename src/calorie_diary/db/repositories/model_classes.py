"""Provide database access to classifier labels."""

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from calorie_diary.db.models import ModelClass


class ModelClassRepository:
    """Read model classes through the caller's database session."""

    def __init__(self, session: Session) -> None:
        """Initialize the repository.

        Args:
            session: Database session managed by the caller.
        """
        self._session = session

    def get_by_names(self, names: Sequence[str]) -> dict[str, ModelClass]:
        """Find model classes by technical label.

        Args:
            names: Technical labels to look up.

        Returns:
            Found classes keyed by their technical labels.
        """
        if not names:
            return {}

        statement = select(ModelClass).where(ModelClass.name.in_(set(names)))
        return {row.name: row for row in self._session.scalars(statement)}

    def list_names(self) -> set[str]:
        """Read all technical labels from the database.

        Returns:
            The set of registered model class names.
        """
        return set(self._session.scalars(select(ModelClass.name)))
