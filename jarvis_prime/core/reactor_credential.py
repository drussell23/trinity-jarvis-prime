"""The one credential J-Prime presents to Reactor-Core.

Reactor refuses every mutation -- the experience batch/stream uploads and the
correction stream included -- without ``Authorization: Bearer <key>``
(``reactor_core.utils.control_plane``). Every J-Prime caller that writes to
Reactor takes its header from here.

The variable is ``REACTOR_CORE_API_KEY``: the name Reactor reads and the name
JARVIS reads (``backend.core.reactor_credential``), so one export configures
all three. ``REACTOR_API_KEY`` -- the name this repo's bridge used before --
is still honoured when the canonical name is unset, so an existing host
configuration keeps working. The key is read fresh and never logged.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, Optional

logger = logging.getLogger(__name__)

ENV_API_KEY = "REACTOR_CORE_API_KEY"
LEGACY_ENV_API_KEY = "REACTOR_API_KEY"

#: What Reactor answers when it will not accept a mutation: no credential
#: (401), a credential it rejects (403), or none configured on its side (503).
REFUSAL_STATUSES = frozenset({401, 403, 503})

_explained: set = set()


def api_key() -> str:
    for name in (ENV_API_KEY, LEGACY_ENV_API_KEY):
        raw = os.environ.get(name, "").strip()
        if raw:
            return raw
    return ""


def auth_headers(key: Optional[str] = None) -> Dict[str, str]:
    """``{"Authorization": "Bearer <key>"}``, or ``{}`` with no key."""
    key = api_key() if key is None else key.strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def explain_refusal(caller: str, status: int, *, key_set: Optional[bool] = None) -> None:
    """Say once per caller WHY Reactor refused, then stay quiet (debug)."""
    if key_set is None:
        key_set = bool(api_key())
    if caller in _explained:
        logger.debug("[ReactorCredential] %s refused again (%d)", caller, status)
        return
    _explained.add(caller)
    hint = (f"{ENV_API_KEY} is set here but Reactor rejected it -- the two values differ"
            if key_set else f"{ENV_API_KEY} is unset in this process")
    logger.warning("[ReactorCredential] Reactor-Core refused %s (HTTP %d): %s.",
                   caller, status, hint)


def reset_for_tests() -> None:
    _explained.clear()


__all__ = ["ENV_API_KEY", "LEGACY_ENV_API_KEY", "REFUSAL_STATUSES", "api_key",
           "auth_headers", "explain_refusal"]
