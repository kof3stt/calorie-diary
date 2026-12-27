"""Configure the FastAPI application and manage its shared resources."""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from calorie_diary.api.exception_handlers import register_exception_handlers
from calorie_diary.api.middleware.stats import ForwardStatsMiddleware
from calorie_diary.api.router import api_router
from calorie_diary.core.config import Settings, get_settings
from calorie_diary.db.repositories.model_classes import ModelClassRepository
from calorie_diary.db.session import (
    create_db_engine,
    create_session_factory,
    is_database_unavailable,
)
from calorie_diary.ml.classes import CLASS_NAMES
from calorie_diary.ml.errors import ModelLoadError
from calorie_diary.services.predictions import ModelState, build_model_state
from calorie_diary.services.stats import ForwardStats

logger = logging.getLogger(__name__)
settings: Settings = get_settings()

INITIAL_RETRY_DELAY = 2
MAX_RETRY_DELAY = 30


def _load_model_state(session_factory: sessionmaker[Session]) -> ModelState:
    """Read the database labels and prepare the selected model.

    Args:
        session_factory: Factory for a short-lived database session.

    Returns:
        Model state with a loaded and warmed-up predictor.

    Raises:
        SQLAlchemyError: The model classes could not be read.
        ModelLoadError: The labels differ or model initialization failed.
    """
    with session_factory() as session:
        class_names = ModelClassRepository(session).list_names()

    return build_model_state(settings=settings.model, class_names=class_names)


async def _initialize_model(
    app: FastAPI,
    session_factory: sessionmaker[Session],
    first_attempt_done: asyncio.Event,
    stopping: asyncio.Event,
) -> None:
    """Initialize the model and retry temporary database failures.

    Args:
        app: FastAPI application that owns the model state.
        session_factory: Factory for database sessions.
        first_attempt_done: Event signalling the first initialization attempt.
        stopping: Event signalling application shutdown.
    """
    retry_delay = INITIAL_RETRY_DELAY

    while not stopping.is_set():
        try:
            model_state = await asyncio.to_thread(
                _load_model_state,
                session_factory,
            )

        except SQLAlchemyError as exc:
            if not is_database_unavailable(exc):
                logger.error(
                    "Cannot read model_classes (%s). Check database migrations.",
                    type(exc).__name__,
                )
                return

            logger.warning(
                "Database unavailable (%s). Retrying model initialization "
                "in %d seconds.",
                type(exc).__name__,
                retry_delay,
            )

        except ModelLoadError as exc:
            logger.error(
                "Cannot initialize %s on %s. %s",
                settings.model.name.value,
                settings.model.device.value,
                exc,
            )
            return

        else:
            if not stopping.is_set():
                app.state.model_state = model_state

                logger.info(
                    "Model %s initialized successfully on %s.",
                    settings.model.name.value,
                    settings.model.device.value,
                )

            return

        finally:
            first_attempt_done.set()

        try:
            await asyncio.wait_for(
                stopping.wait(),
                timeout=retry_delay,
            )
        except TimeoutError:
            retry_delay = min(retry_delay * 2, MAX_RETRY_DELAY)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Initialize and release resources shared by one application process.

    Args:
        app: FastAPI application that owns the resources.

    Yields:
        Control to FastAPI while the application serves requests.
    """
    engine = create_db_engine(settings.db.url)

    try:
        session_factory = create_session_factory(engine)

        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.forward_stats = ForwardStats()

        app.state.model_state = ModelState(
            model_name=settings.model.name.value,
            num_classes=len(CLASS_NAMES),
            predictor=None,
        )

        first_attempt_done = asyncio.Event()
        stopping = asyncio.Event()

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(
                _initialize_model(
                    app=app,
                    session_factory=session_factory,
                    first_attempt_done=first_attempt_done,
                    stopping=stopping,
                )
            )

            try:
                await first_attempt_done.wait()
                yield
            finally:
                stopping.set()

    finally:
        app.state.model_state = None
        app.state.forward_stats = None
        app.state.session_factory = None
        app.state.engine = None

        await asyncio.to_thread(engine.dispose)


app: FastAPI = FastAPI(
    title=settings.app.name,
    version=settings.app.version,
    lifespan=lifespan,
)

app.include_router(api_router)
register_exception_handlers(app)
app.add_middleware(ForwardStatsMiddleware)
