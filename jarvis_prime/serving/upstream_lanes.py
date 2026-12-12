"""
upstream_lanes - the Mind answers through an upstream model when it does not
run one itself.

WHY
---
On a host that cannot hold a model (the hollow client: a 16 GB Mac), J-Prime's
chat endpoint forwarded to a GCP VM or answered 503 -- "Hollow client mode
active but no GCP endpoint configured". The Body, with no Mind to ask, called
providers itself; and when its local model was parked for memory pressure and
its one cloud fallback had no credit, nothing answered at all (2026-11-11:
"not ready: Answering").

The operator's decision: Doubleword is the primary model, and it is the
MIND's lane -- the Body asks the Mind, the Mind decides who answers.

WHAT
----
A *lane* is one upstream that can answer a chat call as a stream of
OpenAI-format chunks. Lanes are tried in the declared order
(``JARVIS_PRIME_UPSTREAM_LANES``, default ``doubleword,gcp``); only configured
lanes are tried. A lane that fails BEFORE its first chunk gives way to the
next; after the first chunk the answer is committed to that lane, and a fault
ends the stream with an error event (a second lane would repeat the opening
words to the listener).

``open_stream`` / ``complete`` / ``sse`` are everything the server needs; it
adds only the HTTP response around them.

Settings (read at call time):

JARVIS_PRIME_UPSTREAM_LANES     order of lanes to try (default "doubleword,gcp")
JARVIS_PRIME_UPSTREAM_PRIMARY   truthy: answer through the lanes even when a
                                local model is loaded (default: only when this
                                host runs none -- the hollow client)
DOUBLEWORD_API_KEY / _MODEL / _REASONING_EFFORT ...   (doubleword_provider)
DOUBLEWORD_VISION_MODEL         the model asked when a call carries an image
                                (the Body sends a screenshot and asks for
                                "jarvis-prime"; which model can SEE is the
                                Mind's knowledge). Unset: an image call is
                                refused by this lane, never sent to a model
                                that cannot see it.
DOUBLEWORD_VISION_COORDINATE_GRID   the grid that model answers positions on
                                (1000: a 0-1000 grid whatever the image's
                                size). Unset: the pixels of the image sent.
                                Reported with each answer (x_jarvis_routing).
DOUBLEWORD_VISION_REASONING_EFFORT  sent with an image call when set
DOUBLEWORD_VISION_ROLES         more vision models, each for what it does best,
                                as JSON: {"<role>": {"model": "org/name",
                                "grid": 1000, "reasoning_effort": "none"}, ...}.
                                A call names its role in its metadata
                                ({"vision_role": "locate"}); a call that names
                                none (or one not declared) is the default model
                                above. Each model's grid and reasoning setting
                                are ITS OWN -- also when a call names the model
                                itself -- and each answer says which role and
                                model served it (x_jarvis_routing).
JARVIS_PAID_LANES_ENABLED       false: the Doubleword lane is switched off
                                (the Body's one spending switch, inherited by
                                this process; it is enforced here, where the
                                money is spent)
GCP_PRIME_ENDPOINT / JARVIS_GCP_PRIME_ENDPOINT        the GCP lane's base URL
JARVIS_PRIME_GCP_CONNECT_TIMEOUT_S / _FIRST_TOKEN_TIMEOUT_S / _IDLE_TIMEOUT_S

Python 3.9+.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

LANES_ENV = "JARVIS_PRIME_UPSTREAM_LANES"
PRIMARY_ENV = "JARVIS_PRIME_UPSTREAM_PRIMARY"
PAID_LANES_ENV = "JARVIS_PAID_LANES_ENABLED"
VISION_MODEL_ENV = "DOUBLEWORD_VISION_MODEL"
VISION_GRID_ENV = "DOUBLEWORD_VISION_COORDINATE_GRID"
VISION_REASONING_ENV = "DOUBLEWORD_VISION_REASONING_EFFORT"
VISION_ROLES_ENV = "DOUBLEWORD_VISION_ROLES"
#: The key in a call's metadata that names the vision role it asks for.
VISION_ROLE_KEY = "vision_role"
DEFAULT_VISION_ROLE = "default"
_DEFAULT_ORDER = "doubleword,gcp"
_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")
#: Content-part types that are an image (OpenAI chat format, and its
#: Responses-API spelling).
_IMAGE_PARTS = ("image_url", "input_image")


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or "").strip() or default


def _env_float(name: str, default: float) -> float:
    try:
        value = float(_env(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


# ---------------------------------------------------------------------------
# The call and its faults
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChatCall:
    """One chat request, as the server received it."""

    messages: List[Dict[str, Any]]
    model: str = ""
    max_tokens: int = 512
    temperature: float = 0.7
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_images(self) -> bool:
        """Does any message carry an image part? Such a call can only be
        answered by a model that sees."""
        for message in self.messages:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, list) and any(
                    isinstance(part, dict) and part.get("type") in _IMAGE_PARTS for part in content):
                return True
        return False


@dataclass(frozen=True)
class VisionModel:
    """One model that sees, with its own declared properties."""

    role: str
    model: str
    grid: Optional[int] = None              # positions on a 0..grid grid; None: the image's pixels
    reasoning_effort: str = ""              # sent with its calls when set


def _grid_of(raw: Any, source: str) -> Optional[int]:
    """A declared coordinate grid, or None (the image's pixels); an unusable
    value is logged and None."""
    if raw in (None, ""):
        return None
    try:
        grid = int(raw)
    except (TypeError, ValueError):
        grid = 0
    if grid <= 0:
        logger.warning("[Upstream] invalid coordinate grid %r in %s; positions taken as image pixels", raw, source)
        return None
    return grid


def vision_roster() -> Dict[str, VisionModel]:
    """Every model that sees, by role: the default one
    (``DOUBLEWORD_VISION_MODEL`` and its settings) and those declared in
    ``DOUBLEWORD_VISION_ROLES``. An entry that cannot be read is logged and
    left out -- never guessed."""
    roster: Dict[str, VisionModel] = {}
    default = _env(VISION_MODEL_ENV)
    if default:
        roster[DEFAULT_VISION_ROLE] = VisionModel(DEFAULT_VISION_ROLE, default,
                                                  _grid_of(_env(VISION_GRID_ENV), VISION_GRID_ENV),
                                                  _env(VISION_REASONING_ENV))
    raw = _env(VISION_ROLES_ENV)
    if raw:
        try:
            declared = json.loads(raw)
        except ValueError as exc:
            logger.warning("[Upstream] %s is not JSON (%s); only the default vision model is used",
                           VISION_ROLES_ENV, exc)
            declared = {}
        for role, spec in (declared.items() if isinstance(declared, dict) else ()):
            model = str((spec or {}).get("model") or "").strip() if isinstance(spec, dict) else ""
            if not role or "/" not in model:
                logger.warning("[Upstream] %s role %r has no provider model (org/name); left out",
                               VISION_ROLES_ENV, role)
                continue
            roster[str(role)] = VisionModel(str(role), model, _grid_of(spec.get("grid"), f"{VISION_ROLES_ENV}.{role}"),
                                            str(spec.get("reasoning_effort") or "").strip())
    return roster


def vision_for(call: "ChatCall") -> Optional[VisionModel]:
    """The model that answers *call*'s image: the model it names, when that is
    one the roster declares (its properties with it); else its role's; else
    the default. None when nothing that sees is declared."""
    roster = vision_roster()
    named = call.model or ""
    if "/" in named:
        return next((v for v in roster.values() if v.model == named), None)
    role = str((call.metadata or {}).get(VISION_ROLE_KEY) or "").strip()
    return roster.get(role) or roster.get(DEFAULT_VISION_ROLE) or (next(iter(roster.values())) if roster else None)


def paid_lanes_switched_off() -> bool:
    """The operator's spending switch says off. Unset is on, as in the Body
    (``governance/paid_lanes``); a value that is neither is logged and on."""
    raw = _env(PAID_LANES_ENV).lower()
    if not raw or raw in _TRUTHY:
        return False
    if raw in _FALSY:
        return True
    logger.warning("[Upstream] invalid %s=%r; treated as on", PAID_LANES_ENV, raw)
    return False


class LaneFault(RuntimeError):
    """One lane could not answer. ``status`` is its HTTP status, 0 for a
    transport fault or a stall."""

    def __init__(self, lane: str, message: str, *, status: int = 0) -> None:
        super().__init__(f"{lane}: {message}")
        self.lane = lane
        self.status = status


class UpstreamUnavailable(RuntimeError):
    """No lane answered. ``faults`` holds what each tried lane said; empty
    when no lane is configured at all."""

    def __init__(self, faults: List[LaneFault]) -> None:
        self.faults = faults
        super().__init__("; ".join(str(f) for f in faults) if faults else
                         "no upstream lane is configured (set DOUBLEWORD_API_KEY, or GCP_PRIME_ENDPOINT)")

    @property
    def configured(self) -> bool:
        return bool(self.faults)


# ---------------------------------------------------------------------------
# Lanes
# ---------------------------------------------------------------------------

class DoublewordLane:
    """Doubleword's realtime plane (reasoning/doubleword_provider)."""

    name = "doubleword"

    def __init__(self) -> None:
        self._provider: Any = None
        self._provider_key = ""

    def configured(self) -> bool:
        return bool(_env("DOUBLEWORD_API_KEY")) and not paid_lanes_switched_off()

    def vision_model(self) -> str:
        return _env(VISION_MODEL_ENV)

    def coordinate_grid(self) -> Optional[int]:
        """The grid the DEFAULT vision model answers positions on, or None:
        the pixels of the image it was sent (a model's property, declared
        beside its name)."""
        return _grid_of(_env(VISION_GRID_ENV), VISION_GRID_ENV)

    def model_for(self, call: ChatCall) -> str:
        """The request's model when it names a provider model (``org/name``);
        for a call that carries an image, the roster's model for it
        (:func:`vision_for`: its role, else the default); otherwise "" -- the
        Mind's configured Doubleword model. The Body asks for
        ``jarvis-prime``, which is the Mind, not a model."""
        if "/" in (call.model or ""):
            return call.model
        if not call.has_images:
            return ""
        seen = vision_for(call)
        return seen.model if seen is not None else ""

    def facts_for(self, call: ChatCall) -> Dict[str, Any]:
        """What the asker must know to use this lane's answer to *call*: for
        an image answered by a declared model, its grid, role and name."""
        seen = vision_for(call) if call.has_images else None
        if seen is None or self.model_for(call) != seen.model:
            return {}
        return {"vision": True, "coordinate_grid": seen.grid, "vision_role": seen.role, "vision_model": seen.model}

    def describe(self) -> Dict[str, Any]:
        configured = self.configured()
        said: Dict[str, Any] = {
            "lane": self.name, "configured": configured,
            "model": _env("DOUBLEWORD_MODEL") or "(provider default)",
            "vision_model": self.vision_model() or None,
            "coordinate_grid": self.coordinate_grid(),
            "vision_roles": {role: v.model for role, v in vision_roster().items()},
            "base_url": _env("DOUBLEWORD_BASE_URL", "https://api.doubleword.ai/v1")}
        if not configured:
            said["why"] = (f"{PAID_LANES_ENV} is off" if paid_lanes_switched_off() and _env("DOUBLEWORD_API_KEY")
                           else "DOUBLEWORD_API_KEY is not set")
        return said

    def _get_provider(self) -> Any:
        from jarvis_prime.reasoning.doubleword_provider import DoublewordModelProvider

        key = _env("DOUBLEWORD_API_KEY")
        if self._provider is None or key != self._provider_key:      # a rotated key gets a new session
            self._provider, self._provider_key = DoublewordModelProvider(), key
        return self._provider

    async def stream(self, call: ChatCall) -> AsyncIterator[Dict[str, Any]]:
        from jarvis_prime.reasoning.doubleword_provider import DoublewordError

        model = self.model_for(call)
        extra: Dict[str, Any] = {}
        if call.has_images:
            if not model:
                # Never to a model that cannot see: it would answer about a
                # screen it was not shown.
                raise LaneFault(self.name, f"the call carries an image and no vision model is configured "
                                           f"(set {VISION_MODEL_ENV})")
            seen = vision_for(call)
            if seen is not None and seen.model == model:
                # The text model's reasoning setting is not the vision model's:
                # each model that sees has its own (empty: none sent).
                extra["reasoning_effort"] = seen.reasoning_effort
        try:
            async for chunk in self._get_provider().stream_chat(
                call.messages, model=model or None,
                max_tokens=call.max_tokens, temperature=call.temperature, **extra,
            ):
                yield chunk
        except DoublewordError as exc:
            raise LaneFault(self.name, str(exc), status=exc.status) from exc

    async def close(self) -> None:
        if self._provider is not None:
            await self._provider.close()
            self._provider = None


class GcpLane:
    """A full J-Prime on a GCP VM, asked over its OpenAI-compatible API."""

    name = "gcp"

    def __init__(self) -> None:
        self._session: Any = None

    def endpoint(self) -> str:
        return (_env("GCP_PRIME_ENDPOINT") or _env("JARVIS_GCP_PRIME_ENDPOINT")).rstrip("/")

    def configured(self) -> bool:
        return bool(self.endpoint())

    def facts_for(self, call: ChatCall) -> Dict[str, Any]:
        return {}                # a full J-Prime states its own facts in its answer

    def describe(self) -> Dict[str, Any]:
        return {"lane": self.name, "configured": self.configured(), "endpoint": self.endpoint() or None}

    async def _get_session(self) -> Any:
        if self._session is None or self._session.closed:
            import aiohttp
            self._session = aiohttp.ClientSession()
        return self._session

    async def stream(self, call: ChatCall) -> AsyncIterator[Dict[str, Any]]:
        import aiohttp

        payload = {"model": call.model or "jarvis-prime", "messages": call.messages,
                   "max_tokens": call.max_tokens, "temperature": call.temperature, "stream": True}
        if call.metadata:
            payload["metadata"] = call.metadata
        first_s = _env_float("JARVIS_PRIME_GCP_FIRST_TOKEN_TIMEOUT_S", 60.0)
        idle_s = _env_float("JARVIS_PRIME_GCP_IDLE_TIMEOUT_S", 60.0)
        timeout = aiohttp.ClientTimeout(
            total=None, sock_connect=_env_float("JARVIS_PRIME_GCP_CONNECT_TIMEOUT_S", 10.0))
        session = await self._get_session()
        try:
            async with session.post(f"{self.endpoint()}/v1/chat/completions", json=payload,
                                    timeout=timeout) as resp:
                if resp.status != 200:
                    raise LaneFault(self.name, f"HTTP {resp.status}: {(await resp.text())[:300]}",
                                    status=resp.status)
                waited = first_s
                while True:
                    try:
                        raw = await asyncio.wait_for(resp.content.readline(), timeout=waited)
                    except asyncio.TimeoutError:
                        raise LaneFault(self.name, f"stream stalled for {waited:.0f}s")
                    if not raw:
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if isinstance(chunk, dict):
                        if chunk.get("error"):
                            raise LaneFault(self.name, f"stream error: {chunk['error']}")
                        waited = idle_s
                        yield chunk
        except LaneFault:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # aiohttp.ClientError, ConnectionResetError, ...
            raise LaneFault(self.name, f"transport fault: {type(exc).__name__}: {exc}") from exc

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None


#: Every lane the Mind knows, by name. One instance each: a lane keeps its
#: HTTP session across calls.
_LANES: Dict[str, Any] = {lane.name: lane for lane in (DoublewordLane(), GcpLane())}


def lane_order() -> List[str]:
    """The declared order, unknown names dropped (logged), duplicates once."""
    order: List[str] = []
    for name in _env(LANES_ENV, _DEFAULT_ORDER).split(","):
        name = name.strip().lower()
        if not name or name in order:
            continue
        if name not in _LANES:
            logger.warning("[Upstream] %s names an unknown lane %r (known: %s)",
                           LANES_ENV, name, ", ".join(sorted(_LANES)))
            continue
        order.append(name)
    return order


def configured_lanes() -> List[Any]:
    return [_LANES[name] for name in lane_order() if _LANES[name].configured()]


def any_configured() -> bool:
    return bool(configured_lanes())


def upstream_is_primary(*, hollow: bool) -> bool:
    """Whether a chat call goes to the lanes before a local model.

    On a host that runs no model (*hollow*) the lanes are the only Mind there
    is. Where a model IS loaded, upstream is primary only by the operator's
    declaration: a GPU host serving its own model at no marginal cost is not
    silently turned into a paying client."""
    if not any_configured():
        return False
    return hollow or _env(PRIMARY_ENV).lower() in _TRUTHY


def status() -> Dict[str, Any]:
    """For /health: which lanes exist, in what order, which are configured,
    and whether any of them can see. No credential ever appears here."""
    return {"order": lane_order(),
            "lanes": [_LANES[name].describe() for name in lane_order()],
            "configured": [lane.name for lane in configured_lanes()],
            "vision": sees()}


def sees() -> bool:
    """Can a configured lane answer a call that carries an image? The GCP
    lane is a full J-Prime, which decides that itself."""
    return any(lane.name != DoublewordLane.name or bool(vision_roster()) for lane in configured_lanes())


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------

async def _commit(first: Dict[str, Any], rest: AsyncIterator[Dict[str, Any]],
                  lane: str) -> AsyncIterator[Dict[str, Any]]:
    yield first
    try:
        async for chunk in rest:
            yield chunk
    except LaneFault as fault:
        # Committed: the listener already has this lane's opening words.
        logger.warning("[Upstream] %s failed mid-answer: %s", lane, fault)
        yield {"error": {"message": str(fault), "lane": lane, "type": "upstream_fault"}}


async def open_stream(call: ChatCall) -> Tuple[str, AsyncIterator[Dict[str, Any]]]:
    """``(lane name, chunks)`` from the first configured lane that produces a
    first chunk. Raises :class:`UpstreamUnavailable` when none does."""
    faults: List[LaneFault] = []
    for lane in configured_lanes():
        chunks = lane.stream(call).__aiter__()
        try:
            first = await chunks.__anext__()
        except StopAsyncIteration:
            faults.append(LaneFault(lane.name, "answered with an empty stream"))
            continue
        except LaneFault as fault:
            logger.warning("[Upstream] %s could not answer: %s", lane.name, fault)
            faults.append(fault)
            continue
        if faults:
            logger.info("[Upstream] answered by %s after %d lane(s) failed", lane.name, len(faults))
        return lane.name, _commit(first, chunks, lane.name)
    raise UpstreamUnavailable(faults)


async def sse(chunks: AsyncIterator[Dict[str, Any]]) -> AsyncIterator[bytes]:
    """The chunks as a server-sent-event body, ``[DONE]`` included."""
    async for chunk in chunks:
        yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


async def complete(call: ChatCall) -> Dict[str, Any]:
    """One whole answer as an OpenAI ``chat.completion`` object, with
    ``x_jarvis_routing`` saying which lane gave it."""
    started = time.time()
    lane, chunks = await open_stream(call)
    content: List[str] = []
    reasoning: List[str] = []
    usage: Dict[str, Any] = {}
    finish = "stop"
    model = call.model
    async for chunk in chunks:
        if chunk.get("error"):
            raise UpstreamUnavailable([LaneFault(lane, str(chunk["error"].get("message", chunk["error"])))])
        model = chunk.get("model") or model
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    message: Dict[str, Any] = {"role": "assistant", "content": "".join(content)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(started),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": int(usage.get("prompt_tokens") or 0),
                  "completion_tokens": int(usage.get("completion_tokens") or 0),
                  "total_tokens": int(usage.get("total_tokens")
                                      or (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0))},
        "x_jarvis_routing": {"mode": "upstream", "lane": lane,
                             "latency_ms": int((time.time() - started) * 1000),
                             **_LANES[lane].facts_for(call)},
    }


async def close() -> None:
    for lane in _LANES.values():
        try:
            await lane.close()
        except Exception:  # noqa: BLE001 -- shutdown never raises
            logger.debug("[Upstream] closing %s failed", lane.name, exc_info=True)


__all__ = ["ChatCall", "LaneFault", "UpstreamUnavailable", "any_configured", "close", "complete",
           "configured_lanes", "lane_order", "open_stream", "paid_lanes_switched_off", "sees", "sse", "status",
           "upstream_is_primary"]
