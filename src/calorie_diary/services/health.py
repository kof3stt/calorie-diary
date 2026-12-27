"""Check database and inference readiness without running inference."""

from sqlalchemy.engine import Engine

from calorie_diary.db.session import ping_database
from calorie_diary.schemas.health import HealthResponse


def check_health(*, engine: Engine, inference_ready: bool) -> HealthResponse:
    """Check both service components and calculate overall readiness.

    Args:
        engine: Existing application database engine.
        inference_ready: Readiness flag of the model.

    Returns:
        A structured readiness response without sensitive diagnostics.
    """
    database_ready = ping_database(engine)
    return HealthResponse(
        status="ready" if inference_ready and database_ready else "not_ready",
        inference_ready=inference_ready,
        database_ready=database_ready,
    )
