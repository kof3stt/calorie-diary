"""Provide database connection helpers for the calorie diary."""

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError


def ping_database(engine: Engine) -> bool:
    """Check database readiness using the application's existing engine.

    Args:
        engine: SQLAlchemy engine created during application startup.

    Returns:
        True if the database responds to SELECT 1 with the expected value.
    """
    try:
        with engine.connect() as connection:
            result: object = connection.scalar(text("SELECT 1"))
            return result == 1
    except SQLAlchemyError:
        return False
