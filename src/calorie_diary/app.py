"""Configure the FastAPI application for the calorie diary.

Attributes:
    app: FastAPI application served by Uvicorn.
"""

from fastapi import FastAPI

from calorie_diary.api.router import api_router
from calorie_diary.core.config import settings

app: FastAPI = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
)

app.include_router(api_router)
