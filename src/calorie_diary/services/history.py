"""Read and validate prediction history."""

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.orm import Session

from calorie_diary.db.models import Prediction
from calorie_diary.db.repositories.predictions import PredictionRepository
from calorie_diary.schemas.history import (
    HistoryDeleteResponse,
    PredictionHistoryItem,
    PredictionHistoryParams,
    PredictionHistoryResponse,
)
from calorie_diary.schemas.predictions import PredictionCandidate
from calorie_diary.services.errors import HistoryDataError


def local_day_bounds(day: date, tz: ZoneInfo) -> tuple[datetime, datetime]:
    """Convert the boundaries of a local calendar day to UTC.

    Args:
        day: Local calendar date to include.
        tz: Time zone used to interpret the date.

    Returns:
        The inclusive start and exclusive end of the day in UTC.

    Raises:
        OverflowError: If either boundary is outside the datetime range.
    """
    start = datetime.combine(day, time.min, tzinfo=tz)
    end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=tz)
    return start.astimezone(UTC), end.astimezone(UTC)


class HistoryService:
    """Read prediction history for the current user."""

    def __init__(self, session: Session, tz: ZoneInfo) -> None:
        """Initialize the service for one request.

        Args:
            session: Database session with no active transaction.
            tz: Time zone used for calendar-day filters.
        """
        self._session = session
        self._tz = tz
        self._repository = PredictionRepository(session)

    def get_history(
        self, *, user_id: int, params: PredictionHistoryParams
    ) -> PredictionHistoryResponse:
        """Return a filtered page from a consistent database snapshot.

        Args:
            user_id: Internal identifier of the history owner.
            params: Validated filters and pagination parameters.

        Returns:
            A page of predictions and the total matching count.

        Raises:
            OverflowError: If the requested day's boundaries cannot be computed.
            HistoryDataError: If the stored history cannot form a valid response.
        """
        start_utc: datetime | None = None
        end_utc: datetime | None = None
        if params.day is not None:
            start_utc, end_utc = local_day_bounds(params.day, self._tz)

        with self._session.begin():
            self._session.execute(
                text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            )
            rows, total = self._repository.list_page(
                user_id=user_id,
                start_utc=start_utc,
                end_utc=end_utc,
                product_code=params.product_code,
                limit=params.limit,
                offset=params.offset,
            )
            try:
                response = PredictionHistoryResponse(
                    items=[self._to_item(row) for row in rows],
                    total=total,
                    limit=params.limit,
                    offset=params.offset,
                )
            except ValidationError as error:
                raise HistoryDataError(
                    "Stored prediction history is invalid."
                ) from error

        return response

    def delete_history(self, *, user_id: int) -> HistoryDeleteResponse:
        """Clear the prediction history of one user.

        Args:
            user_id: Internal identifier of the history owner.

        Returns:
            The number of predictions deleted in the transaction.
        """
        with self._session.begin():
            count = self._repository.delete_by_user(user_id=user_id)
            response = HistoryDeleteResponse(deleted_count=count)

        return response

    @staticmethod
    def _to_item(row: Prediction) -> PredictionHistoryItem:
        """Convert a stored prediction and its candidates to a history item.

        Args:
            row: Prediction with its candidates and their classes loaded.

        Returns:
            The validated history item.
        """
        return PredictionHistoryItem(
            prediction_id=row.id,
            model_name=row.model_name,
            model_version=row.model_version,
            created_at=row.created_at,
            candidates=[
                PredictionCandidate(
                    class_id=item.class_id,
                    name=item.model_class.name,
                    name_ru=item.model_class.name_ru,
                    rank=item.rank,
                    score=item.score,
                )
                for item in row.candidates
            ],
        )
