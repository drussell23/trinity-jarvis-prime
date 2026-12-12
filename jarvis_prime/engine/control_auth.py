"""Who may change what J-Prime serves.

The control routes -- the training lease, adapter publish / activate /
rollback / reject, evaluation scopes, unload -- decide which weights answer
every later request. Until this module they took no credential, so any
process that could reach the port could swap the adapter mid-session or take
the card away from inference (and under WSL mirrored networking that is any
process on the box).

The credential is a bearer token, resolved once when the app is built:

1. ``JPRIME_CONTROL_TOKEN`` -- the operator supplies it.
2. Otherwise a token FILE: ``JPRIME_CONTROL_TOKEN_FILE``, else
   ``control_token`` in the engine's own state dir (``EngineConfig.state_dir``,
   the directory that already holds ``engines.json``). A missing file is
   created on first start with mode 0600 and a token from :mod:`secrets`, so a
   fresh install is protected with no setup step; only its PATH is logged.
   Possession of the file is the authority: the same OS user that runs the
   engine.

When neither can be had (an unwritable state dir, an empty or unreadable file,
a file other users can read) the control routes refuse with 503 and say why.
They never fall open: a misconfigured engine keeps serving inference and stops
accepting changes, which is the safe half to keep.

``GET /v1/control`` publishes where the credential comes from -- never the
credential -- so a client finds the token file the engine actually uses
instead of re-deriving the engine's path rules.
"""
from __future__ import annotations

import hmac
import logging
import os
import secrets
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

ENV_TOKEN = "JPRIME_CONTROL_TOKEN"
ENV_TOKEN_FILE = "JPRIME_CONTROL_TOKEN_FILE"
TOKEN_FILE_NAME = "control_token"
SCHEME = "bearer"

_POSIX = os.name != "nt"


@dataclass(frozen=True)
class ControlCredential:
    """The engine's answer to "may this request change what I serve?"."""

    source: str                      # "env" | "file" | "unavailable"
    path: Optional[Path] = None
    reason: str = ""
    _secret: bytes = field(default=b"", repr=False, compare=False)

    @property
    def available(self) -> bool:
        return bool(self._secret)

    def verify(self, presented: str) -> bool:
        """Constant-time comparison; an unavailable credential admits nobody."""
        if not self._secret or not presented:
            return False
        return hmac.compare_digest(presented.encode("utf-8"), self._secret)

    def describe(self) -> Dict[str, Any]:
        """What a client needs to find the credential. Never the secret."""
        return {"scheme": SCHEME, "source": self.source,
                "token_env": ENV_TOKEN if self.source == "env" else None,
                "token_file": str(self.path) if self.source == "file" and self.path else None,
                "available": self.available, "reason": self.reason or None}


def _unavailable(reason: str, path: Optional[Path] = None) -> ControlCredential:
    return ControlCredential("unavailable", path, reason)


def _loose(mode: int) -> bool:
    return _POSIX and bool(mode & (stat.S_IRWXG | stat.S_IRWXO))


def _create(path: Path) -> None:
    """Write a fresh token so the file is never seen half-written: the bytes
    go to a private temp file first, then a hard link publishes it -- and a
    link onto an existing name fails, so two engines starting together agree
    on whichever token landed first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(secrets.token_urlsafe() + "\n")
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _from_file(path: Path) -> ControlCredential:
    try:
        if not path.exists():
            _create(path)
            logger.warning("[Engine] created a control token at %s (mode 0600); clients "
                           "of the control routes read it from there", path)
        st = path.stat()
        if not stat.S_ISREG(st.st_mode):
            return _unavailable(f"{path} is not a regular file", path)
        if _loose(st.st_mode):
            return _unavailable(f"{path} is readable by other users; chmod 600 it", path)
        secret = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return _unavailable(f"control token file {path}: {type(exc).__name__}: {exc.strerror or exc}",
                            path)
    if not secret:
        return _unavailable(f"control token file {path} is empty", path)
    return ControlCredential("file", path, "", secret.encode("utf-8"))


def resolve(state_dir: Path, environ: Optional[Dict[str, str]] = None) -> ControlCredential:
    """The credential for an engine whose state lives in *state_dir*. NEVER
    raises: every failure is an unavailable credential carrying its reason."""
    env = os.environ if environ is None else environ
    try:
        token = (env.get(ENV_TOKEN) or "").strip()
        if token:
            return ControlCredential("env", None, "", token.encode("utf-8"))
        raw = (env.get(ENV_TOKEN_FILE) or "").strip()
        return _from_file(Path(raw).expanduser() if raw else Path(state_dir) / TOKEN_FILE_NAME)
    except Exception as exc:  # noqa: BLE001 -- an unresolvable credential refuses, never opens
        return _unavailable(f"control credential unresolvable: {type(exc).__name__}")


def bearer(authorization: str) -> str:
    """The token in an ``Authorization: Bearer <token>`` header, else ''."""
    scheme, _, value = (authorization or "").strip().partition(" ")
    return value.strip() if scheme.lower() == SCHEME else ""
