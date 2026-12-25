"""Provide database access to predictions and their candidates."""

from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, selectinload
from sqlalchemy.sql.elements import ColumnElement

from calorie_diary.db.models import ModelClass, Prediction, PredictionCandidateRow
from calorie_diary.schemas.predictions import PredictionCandidate


class PredictionRepository:
    """Store and retrieve predictions through a database session."""

    def __init__(self, session: Session) -> None:
        """Initialize the repository.

        Args:
            session: Database session managed by the caller.
        """
        self._session = session

    def add(
        self,
        *,
        user_id: int,
        model_name: str,
        model_version: str | None,
        inference_time_ms: float,
        candidates: Sequence[PredictionCandidate],
    ) -> Prediction:
        """Save a prediction and its candidates in the current transaction.

        Args:
            user_id: Internal identifier of the user who requested recognition.
            model_name: Name of the model used for inference.
            model_version: Version of the model weights, if recorded.
            inference_time_ms: Inference duration in milliseconds.
            candidates: Ranked candidates with database class identifiers.

        Returns:
            The prediction with its generated database identifier.

        Raises:
            IntegrityError: If a database constraint rejects the stored data.
        """
        prediction = Prediction(
            user_id=user_id,
            model_name=model_name,
            model_version=model_version,
            inference_time_ms=inference_time_ms,
        )
        prediction.candidates = [
            PredictionCandidateRow(
                class_id=item.class_id,
                rank=item.rank,
                score=item.score,
            )
            for item in candidates
        ]
        self._session.add(prediction)
        self._session.flush()
        return prediction

    def list_page(
        self,
        *,
        user_id: int,
        start_utc: datetime | None,
        end_utc: datetime | None,
        product_code: str | None,
        limit: int,
        offset: int,
    ) -> tuple[list[Prediction], int]:
        """Read a page of predictions and count all matching records.

        Args:
            user_id: Internal identifier of the history owner.
            start_utc: Inclusive start of the UTC interval, if requested.
            end_utc: Exclusive end of the UTC interval, if requested.
            product_code: Technical label of the first-ranked class, if requested.
            limit: Maximum number of predictions to return.
            offset: Number of matching predictions to skip.

        Returns:
            The page with candidates loaded and the total matching count.

        Raises:
            ValueError: If only one time boundary is provided.
        """
        filters: list[ColumnElement[bool]] = [Prediction.user_id == user_id]

        if start_utc is not None and end_utc is not None:
            filters.extend(
                (Prediction.created_at >= start_utc, Prediction.created_at < end_utc)
            )
        elif start_utc is not None or end_utc is not None:
            raise ValueError("Both UTC boundaries must be provided together.")

        if product_code is not None:
            first_matches = (
                select(PredictionCandidateRow.prediction_id)
                .join(PredictionCandidateRow.model_class)
                .where(
                    PredictionCandidateRow.prediction_id == Prediction.id,
                    PredictionCandidateRow.rank == 1,
                    ModelClass.name == product_code,
                )
                .exists()
            )
            filters.append(first_matches)

        count_statement = select(func.count()).select_from(Prediction).where(*filters)
        total = self._session.execute(count_statement).scalar_one()

        page_statement = (
            select(Prediction)
            .where(*filters)
            .order_by(Prediction.created_at.desc(), Prediction.id.desc())
            .limit(limit)
            .offset(offset)
            .options(
                selectinload(Prediction.candidates).joinedload(
                    PredictionCandidateRow.model_class
                )
            )
        )
        return list(self._session.scalars(page_statement)), total

    def delete_by_user(self, *, user_id: int) -> int:
        """Delete all predictions owned by one user.

        Args:
            user_id: Internal identifier of the history owner.

        Returns:
            Number of deleted predictions.
        """
        removed = (
            delete(Prediction)
            .where(Prediction.user_id == user_id)
            .returning(Prediction.id)
            .cte("removed")
        )
        statement = select(func.count()).select_from(removed)
        return self._session.execute(statement).scalar_one()
