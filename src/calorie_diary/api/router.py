"""Combine the routers of the calorie diary API.

Attributes:
    api_router: Main router that groups the application's API routes.
"""

from fastapi import APIRouter

from calorie_diary.api.routes import auth, health, history, predictions, stats, system

api_router: APIRouter = APIRouter()

api_router.include_router(system.router)
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(predictions.router)
api_router.include_router(history.router)
api_router.include_router(stats.router)
