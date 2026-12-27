"""Expose process-wide forward request statistics."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response

from calorie_diary.api.dependencies import get_current_user_id
from calorie_diary.schemas.stats import ServiceStatsResponse
from calorie_diary.services.stats import ForwardStats

router = APIRouter(tags=["Stats"])


def get_forward_stats(request: Request) -> ForwardStats:
    """Retrieve the statistics collector created during app startup.

    Args:
        request: Current HTTP request.

    Returns:
        Shared collector for the application process.
    """
    stats: ForwardStats = request.app.state.forward_stats
    return stats


@router.get(
    "/stats",
    summary="Статистика POST /forward",
    description="Счётчики процесса и квантили за последние 500 ответов, мс",
    responses={401: {"description": "Требуется действующий JWT"}},
)
def get_stats(
    response: Response,
    user_id: Annotated[int, Depends(get_current_user_id)],
    stats: Annotated[ForwardStats, Depends(get_forward_stats)],
) -> ServiceStatsResponse:
    """Return the process-wide statistics to an authenticated user.

    Args:
        response: HTTP response used to disable caching.
        user_id: Authenticated internal user ID; aggregates are not user-specific.
        stats: Shared forward statistics collector.

    Returns:
        Current request and latency aggregates.
    """
    response.headers["Cache-Control"] = "no-store"
    return stats.snapshot()
