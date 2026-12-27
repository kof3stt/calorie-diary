"""Exercise actual ORM filtering and paging on isolated synthetic rows.

The small SQLite fixture tests portable query semantics, not PostgreSQL DDL or
transaction durability. The Compose acceptance suite covers those separately.
"""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from calorie_diary.db.models import ModelClass, Prediction, PredictionCandidateRow
from calorie_diary.db.repositories.predictions import PredictionRepository

DAY = datetime(2026, 12, 20, 12, tzinfo=UTC)


@pytest.fixture
def repository() -> Iterator[PredictionRepository]:
    """Create disposable query tables and insert test data with tied timestamps."""
    engine = create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            # Minimal portable projection of the three tables used by list_page.
            # Do not substitute these test tables for the actual Alembic migrations.
            connection.exec_driver_sql(
                "CREATE TABLE model_classes (id INTEGER PRIMARY KEY, "
                "name TEXT NOT NULL, name_ru TEXT NOT NULL)"
            )
            connection.exec_driver_sql(
                "CREATE TABLE predictions (id INTEGER PRIMARY KEY, "
                "user_id INTEGER NOT NULL, model_name TEXT NOT NULL, "
                "model_version TEXT, inference_time_ms REAL, created_at DATETIME)"
            )
            connection.exec_driver_sql(
                "CREATE TABLE prediction_candidates (prediction_id INTEGER, "
                "class_id INTEGER, rank INTEGER, score REAL, "
                "PRIMARY KEY (prediction_id, rank))"
            )
        with Session(engine) as session:
            session.add_all(
                [
                    ModelClass(id=1, name="apple", name_ru="Яблоко"),
                    ModelClass(id=2, name="bread", name_ru="Хлеб"),
                ]
            )
            # IDs 1–6 belong to user 1; IDs 2 and 4 have a different top class.
            # All five matching rows share one timestamp; ID breaks the tie.
            for pid, owner, top, timestamp in [
                (1, 1, 1, DAY),
                (2, 1, 2, DAY),
                (3, 1, 1, DAY),
                (4, 1, 2, DAY),
                (5, 1, 1, DAY),
                (6, 1, 1, DAY),
                (7, 2, 1, DAY),
                (8, 1, 1, DAY - timedelta(days=1)),
                (9, 1, 1, DAY),
            ]:
                session.add(
                    Prediction(
                        id=pid,
                        user_id=owner,
                        model_name="CNN",
                        model_version=None,
                        inference_time_ms=1.0,
                        created_at=timestamp,
                        candidates=[
                            PredictionCandidateRow(class_id=top, rank=1, score=0.8),
                            PredictionCandidateRow(class_id=3 - top, rank=2, score=0.1),
                        ],
                    )
                )
            session.commit()
            yield PredictionRepository(session)
    finally:
        engine.dispose()


def test_filter_before_pagination_and_stable_order(
    repository: PredictionRepository,
) -> None:
    """Verify consecutive pages without skips, duplicates, or another user's rows."""

    def page(offset: int) -> tuple[list[Prediction], int]:
        return repository.list_page(
            user_id=1,
            start_utc=DAY - timedelta(hours=12),
            end_utc=DAY + timedelta(hours=12),
            product_code="apple",
            limit=2,
            offset=offset,
        )

    first, total1 = page(0)
    second, total2 = page(2)
    third, total3 = page(4)
    assert total1 == total2 == total3 == 5
    ids = [item.id for item in first + second + third]
    assert ids == [9, 6, 5, 3, 1]
    assert len(set(ids)) == 5


def test_empty_filter_and_owner_isolation(repository: PredictionRepository) -> None:
    """Return no results for an unmatched class and scope history to the owner."""
    zero, total = repository.list_page(
        user_id=1,
        start_utc=None,
        end_utc=None,
        product_code="missing",
        limit=10,
        offset=0,
    )
    assert zero == [] and total == 0
    rows, total = repository.list_page(
        user_id=2,
        start_utc=None,
        end_utc=None,
        product_code="apple",
        limit=10,
        offset=0,
    )
    assert [row.id for row in rows] == [7] and total == 1
