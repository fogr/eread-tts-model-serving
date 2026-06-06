# app/deps.py
"""Process-wide engine singleton + FastAPI dependency (overridable in tests)."""
from __future__ import annotations

from functools import lru_cache

from app.config import Settings
from app.engine import Engine, VieNeuEngine


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@lru_cache(maxsize=1)
def _engine_singleton() -> VieNeuEngine:
    return VieNeuEngine(get_settings())


def get_engine() -> Engine:
    """FastAPI dependency. Tests override this via app.dependency_overrides."""
    return _engine_singleton()
