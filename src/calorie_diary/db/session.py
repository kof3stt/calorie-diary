"""Provide database connection helpers for the calorie diary."""

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker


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


def create_db_engine(database_url: str) -> Engine:
    """Create the PostgreSQL engine used by the application.

    Args:
        database_url: SQLAlchemy connection URL for the PostgreSQL database.

    Returns:
        Configured engine for application database connections.
    """
    return create_engine(
        database_url,
        pool_pre_ping=True,
        echo=False,
        hide_parameters=True,
        connect_args={"connect_timeout": 3},
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Build the session factory without opening a session.

    Args:
        engine: Database engine to bind to new sessions.

    Returns:
        Factory that creates sessions bound to the engine.
    """
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
