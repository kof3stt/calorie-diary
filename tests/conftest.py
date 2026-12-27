"""Provide isolated settings for the test suite without using local credentials."""

import os
import secrets

import torch

# The unit suite must never connect to a developer's existing database.
os.environ.update(
    DB_HOST="127.0.0.1",
    DB_PORT="1",
    DB_NAME="calorie_diary_unit_test",
    DB_USER="unit_test",
    DB_PASSWORD="unit-test-only",
    JWT_SECRET=secrets.token_hex(32),
    BOT_API_KEY=secrets.token_hex(32),
    JWT_TTL_SECONDS="900",
    MODEL_NAME="CNN",
    MODEL_DEVICE="cpu",
    MODEL_DIR="artifacts",
    APP_TIMEZONE="Europe/Moscow",
)
torch.set_num_threads(min(torch.get_num_threads(), 4))
