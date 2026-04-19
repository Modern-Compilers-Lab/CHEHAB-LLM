"""FastAPI dependencies (engine handle, auth, shared keepalive state).

The engine + keepalive state are singleton module-level objects initialized
by ``main.lifespan``. We expose them through FastAPI dependencies so routes
import ``Depends(get_engine)`` instead of the singletons directly — makes
mock-based tests possible later.
"""

from __future__ import annotations

from typing import Optional

from fastapi import Depends, Header, HTTPException, status

from .config import Settings, get_settings
from .engine import GRPOEngine
from .keepalive import KeepaliveState

# Populated by ``main.lifespan`` at startup. Do not set these directly.
_engine: Optional[GRPOEngine] = None
_keepalive_state: Optional[KeepaliveState] = None


def set_engine(engine: GRPOEngine) -> None:
    global _engine
    _engine = engine


def set_keepalive_state(state: KeepaliveState) -> None:
    global _keepalive_state
    _keepalive_state = state


def get_engine() -> GRPOEngine:
    if _engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Engine not initialized yet.",
        )
    return _engine


def get_keepalive_state() -> Optional[KeepaliveState]:
    return _keepalive_state


def require_auth(
    settings: Settings = Depends(get_settings),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """Optional bearer-token gate. No-op if ``GRPO_API_TOKEN`` is unset."""
    if not settings.api_token:
        return
    expected = f"Bearer {settings.api_token}"
    if authorization != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
