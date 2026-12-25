"""Provide test-only settings for imports without requiring a local .env."""

import os
import secrets

import torch

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://localhost/diary_test")
os.environ.setdefault("JWT_SECRET", secrets.token_hex(32))
os.environ.setdefault("BOT_API_KEY", secrets.token_hex(32))
torch.set_num_threads(min(torch.get_num_threads(), 4))
