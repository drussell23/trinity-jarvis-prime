"""
mind_env - the Mind's own configuration file.

Stdlib only (plus python-dotenv when installed): run_server.py loads this
before anything else, including the hollow-client guard's heavy-import block.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

ENV_FILE_VAR = "JARVIS_PRIME_ENV_FILE"

#: What this process applied (its configuration is part of what it runs):
#: reported in the code identity, so the Body's sibling check judges a Mind
#: whose .env changed after it started as stale, like one whose code changed.
_APPLIED: Dict[str, Any] = {"path": None}


def load_mind_env(default_dir: Path) -> Dict[str, List[str]]:
    """Load the Mind's own ``.env`` (``default_dir/.env``; ``JARVIS_PRIME_ENV_FILE``
    names another) into the environment.

    The Mind's file is the AUTHORITY for what it defines: a value there
    replaces one inherited from whatever launched this process. It used to be
    the other way round ("the real environment always wins"), and on
    2026-11-11 the Body's kernel -- whose own env files carried
    ``DOUBLEWORD_MODEL`` naming a model Doubleword had shut down -- started
    the Mind, the stale name beat the Mind's configured one, and every answer
    was an HTTP 410. A launcher starts the Mind; it does not configure it.
    To run with other settings, point ``JARVIS_PRIME_ENV_FILE`` at another
    file (or at nothing: a path that does not exist loads nothing).

    Returns ``{"set": [...], "replaced": [...]}`` -- names only, never a
    value. NEVER raises."""
    result: Dict[str, List[str]] = {"set": [], "replaced": []}
    path = Path(os.environ.get(ENV_FILE_VAR) or Path(default_dir) / ".env")
    try:
        if not path.is_file():
            return result
        try:
            from dotenv import dotenv_values
            values = dict(dotenv_values(path))
        except ImportError:                      # one KEY=VALUE per line is all this file is
            values = {}
            for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip('"').strip("'")
        for key, value in values.items():
            if not key or value is None:
                continue
            inherited = os.environ.get(key)
            if inherited is None:
                result["set"].append(key)
            elif inherited != value:
                result["replaced"].append(key)
            os.environ[key] = value
        _APPLIED["path"] = str(path.resolve())
        return result
    except Exception:  # noqa: BLE001 -- an unreadable file never stops the Mind
        return result


def applied_files() -> List[str]:
    """The configuration files this process applied (absolute paths) -- what
    the code identity reports as ``config`` (engine/code_identity.py)."""
    return [_APPLIED["path"]] if _APPLIED["path"] else []


__all__ = ["ENV_FILE_VAR", "applied_files", "load_mind_env"]
