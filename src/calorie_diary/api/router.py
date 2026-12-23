"""Combine the routers of the calorie diary API.

Attributes:
    api_router: Main router that groups the application's API routes.
"""

from fastapi import APIRouter

from calorie_diary.api.routes import system

api_router: APIRouter = APIRouter()

api_router.include_router(system.router)
