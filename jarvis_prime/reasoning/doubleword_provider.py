"""
DoublewordModelProvider — Doubleword inference for the Mind, in real time.

Doubleword's OpenAI-compatible API (https://api.doubleword.ai/v1) has two
planes, and this provider speaks both:

  - **Realtime (default):** ``POST /chat/completions`` with ``stream: true``,
    answered as server-sent events. First token in under a second (measured
    2026-11-11: 0.77 s). This is what serves a conversation: ``stream_chat``
    yields each chunk as it arrives, ``chat`` and ``infer`` collect them.
  - **Batch:** upload a JSONL, poll, retrieve (1h window, cheaper). For work
    nobody is waiting on: ``infer_batch``, and fire-and-forget
    ``submit_batch`` / ``retrieve_batch`` (DPO scoring in Reactor-Core).

Until 2026-11-11 this was batch-only -- "for real-time interactive tasks, use
Claude or local models" -- so the Mind could not answer a person through
Doubleword at all, and the Body called Doubleword itself.

The realtime plane is selected by ``service_tier`` in the request body
(``priority``); without it Doubleword serves the default async tier (measured
~66 s to first token on a large model). An endpoint that rejects the parameter
is remembered and asked without it.

Environment variables
---------------------
DOUBLEWORD_API_KEY        str   (required) — Bearer token
DOUBLEWORD_BASE_URL       str   (default https://api.doubleword.ai/v1)
DOUBLEWORD_MODEL          str   (default Qwen/Qwen3.5-397B-A17B-FP8)
DOUBLEWORD_WINDOW         str   (default 1h) — batch completion window
DOUBLEWORD_POLL_INTERVAL  int   (default 10) — seconds between status polls
DOUBLEWORD_MAX_WAIT       int   (default 3600) — max seconds to wait for batch
DOUBLEWORD_MAX_TOKENS     int   (default 4096) — default max output tokens
DOUBLEWORD_MODE           str   (default realtime) — what ``infer`` uses: realtime | batch
DOUBLEWORD_RT_SERVICE_TIER str  (default priority) — realtime tier selector; empty sends none
DOUBLEWORD_REASONING_EFFORT str (default unset) — e.g. "none" for a fast conversational model
DOUBLEWORD_FIRST_TOKEN_TIMEOUT_S float (default 30) — no first chunk by then is a fault
DOUBLEWORD_STREAM_IDLE_TIMEOUT_S float (default 30) — silence between chunks
DOUBLEWORD_CONNECT_TIMEOUT_S     float (default 10)
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class DoublewordError(RuntimeError):
    """Doubleword refused or failed a realtime request. ``status`` is the HTTP
    status (0 for a transport fault or a timeout); ``body`` what it said."""

    def __init__(self, message: str, *, status: int = 0, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


def _setting(name: str, default: str) -> str:
    """Read at call time: the Mind's configuration can change while it runs."""
    return (os.environ.get(name) or "").strip() or default


def _setting_float(name: str, default: float) -> float:
    try:
        value = float(_setting(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


#: (base_url, model) pairs whose endpoint rejected ``service_tier``: learned by
#: observation, per process, so the parameter is not sent there again.
_TIER_REJECTED: Set[Tuple[str, str]] = set()

# ---------------------------------------------------------------------------
# Configuration (all env-var driven)
# ---------------------------------------------------------------------------
_API_KEY = os.environ.get("DOUBLEWORD_API_KEY", "")
_BASE_URL = os.environ.get("DOUBLEWORD_BASE_URL", "https://api.doubleword.ai/v1")
_MODEL = os.environ.get("DOUBLEWORD_MODEL", "Qwen/Qwen3.5-397B-A17B-FP8")
_WINDOW = os.environ.get("DOUBLEWORD_WINDOW", "1h")
_POLL_INTERVAL = int(os.environ.get("DOUBLEWORD_POLL_INTERVAL", "10"))
_MAX_WAIT = int(os.environ.get("DOUBLEWORD_MAX_WAIT", "3600"))
_DEFAULT_MAX_TOKENS = int(os.environ.get("DOUBLEWORD_MAX_TOKENS", "4096"))

# Pricing (March 2026)
_INPUT_COST_PER_M = float(os.environ.get("DOUBLEWORD_INPUT_COST_PER_M", "0.10"))
_OUTPUT_COST_PER_M = float(os.environ.get("DOUBLEWORD_OUTPUT_COST_PER_M", "0.40"))


class DoublewordModelProvider:
    """ModelProvider implementation for Doubleword: realtime (SSE) and batch.

    Satisfies the ModelProvider protocol used by J-Prime's reasoning graph
    (``infer``), and streams for the server's chat endpoint (``stream_chat``).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        # Read when the provider is BUILT, not when this module was imported:
        # the Mind loads its own .env at startup, after imports have run.
        self._api_key = api_key or _setting("DOUBLEWORD_API_KEY", _API_KEY)
        self._model = model or _setting("DOUBLEWORD_MODEL", _MODEL)
        self._base_url = base_url or _setting("DOUBLEWORD_BASE_URL", _BASE_URL)
        self._session = None  # lazy aiohttp session
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cost = 0.0
        self._request_count = 0

    # ------------------------------------------------------------------
    # ModelProvider protocol
    # ------------------------------------------------------------------

    async def infer(
        self,
        messages: List[Dict],
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
        timeout_s: Optional[float] = None,
    ) -> Dict:
        """One answer. Realtime by default (``DOUBLEWORD_MODE``); the batch
        plane when the operator selects it for work nobody is waiting on.

        Returns a dict with at least 'content' (the model's response text).
        Also includes 'reasoning_content' if the model produced chain-of-thought.
        A fault is reported as ``{"content": "", "error": ...}``, as the batch
        path always did, so the reasoning graph's callers need no new branch.
        """
        if _setting("DOUBLEWORD_MODE", "realtime").lower() == "batch":
            return await self.infer_batch(
                messages, max_tokens=max_tokens, temperature=temperature,
                timeout_s=3600.0 if timeout_s is None else timeout_s,
            )
        try:
            call = self.chat(messages, max_tokens=max_tokens, temperature=temperature)
            return await (call if timeout_s is None else asyncio.wait_for(call, timeout=timeout_s))
        except asyncio.TimeoutError:
            logger.error("[Doubleword] realtime answer exceeded %.0fs", timeout_s or 0.0)
            return {"content": "", "error": "Doubleword realtime timed out"}
        except DoublewordError as exc:
            logger.error("[Doubleword] realtime request failed: %s", exc)
            return {"content": "", "error": str(exc)}

    # ------------------------------------------------------------------
    # Realtime plane (server-sent events)
    # ------------------------------------------------------------------

    def _realtime_body(self, messages: List[Dict], *, model: str, max_tokens: int,
                       temperature: float, reasoning_effort: Optional[str],
                       stop: Optional[List[str]]) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            # The last chunk then carries token usage, which is how a stream is costed.
            "stream_options": {"include_usage": True},
        }
        effort = reasoning_effort if reasoning_effort is not None else _setting("DOUBLEWORD_REASONING_EFFORT", "")
        if effort:
            body["reasoning_effort"] = effort
        if stop:
            body["stop"] = stop
        # Unset means the realtime tier; set-but-empty is the operator saying
        # "send none" -- so this one is not read through _setting.
        raw_tier = os.environ.get("DOUBLEWORD_RT_SERVICE_TIER")
        tier = "priority" if raw_tier is None else raw_tier.strip()
        if tier.lower() not in ("", "none", "off") and (self._base_url, model) not in _TIER_REJECTED:
            body["service_tier"] = tier
        return body

    async def stream_chat(
        self,
        messages: List[Dict],
        *,
        model: Optional[str] = None,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
        reasoning_effort: Optional[str] = None,
        stop: Optional[List[str]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Yield each OpenAI-format chunk of one realtime answer as it arrives.

        The chunks are Doubleword's own (``choices[].delta.content`` /
        ``.reasoning_content``, then a usage chunk), so a server can re-emit
        them as its own SSE unchanged. Ends after ``[DONE]``. Raises
        :class:`DoublewordError` -- before the first chunk for a refusal, or
        mid-stream for a transport fault or a stalled stream.
        """
        if not self._api_key:
            raise DoublewordError("DOUBLEWORD_API_KEY not set")
        import aiohttp

        model_id = model or self._model
        body = self._realtime_body(messages, model=model_id, max_tokens=max_tokens,
                                   temperature=temperature, reasoning_effort=reasoning_effort, stop=stop)
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json",
                   "Accept": "text/event-stream"}
        first_s = _setting_float("DOUBLEWORD_FIRST_TOKEN_TIMEOUT_S", 30.0)
        idle_s = _setting_float("DOUBLEWORD_STREAM_IDLE_TIMEOUT_S", 30.0)
        # No total ceiling on the stream: a long answer is not a fault. The
        # connect, the first chunk and the silence between chunks are bounded.
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=_setting_float("DOUBLEWORD_CONNECT_TIMEOUT_S", 10.0))
        session = await self._get_session()
        url = f"{self._base_url.rstrip('/')}/chat/completions"
        usage: Dict[str, Any] = {}
        try:
            for attempt in (1, 2):
                async with session.post(url, json=body, headers=headers, timeout=timeout) as resp:
                    if resp.status != 200:
                        text = (await resp.text())[:2000]
                        # An endpoint that does not know `service_tier` says so
                        # in a 4xx naming it: remember, and ask once without.
                        if (attempt == 1 and "service_tier" in body and resp.status in (400, 422)
                                and "service_tier" in text.lower()):
                            _TIER_REJECTED.add((self._base_url, model_id))
                            body.pop("service_tier")
                            logger.info("[Doubleword] %s rejects service_tier; asking without it", model_id)
                            continue
                        raise DoublewordError(f"Doubleword answered HTTP {resp.status}: {text[:300]}",
                                              status=resp.status, body=text)
                    waited = first_s
                    while True:
                        try:
                            raw = await asyncio.wait_for(resp.content.readline(), timeout=waited)
                        except asyncio.TimeoutError:
                            kind = "first chunk" if waited == first_s else "next chunk"
                            raise DoublewordError(f"Doubleword stream stalled: no {kind} within {waited:.0f}s")
                        if not raw:                       # the server closed the stream
                            break
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue                      # comments / keep-alives / event names
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except ValueError:
                            continue
                        if isinstance(chunk, dict):
                            if isinstance(chunk.get("error"), (dict, str)):
                                raise DoublewordError(f"Doubleword stream error: {chunk['error']}")
                            if isinstance(chunk.get("usage"), dict):
                                usage = chunk["usage"]
                            waited = idle_s
                            yield chunk
                    break
        except DoublewordError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # aiohttp.ClientError, ConnectionResetError, ...
            raise DoublewordError(f"Doubleword transport fault: {type(exc).__name__}: {exc}") from exc
        finally:
            self._account(usage)

    async def chat(
        self,
        messages: List[Dict],
        *,
        model: Optional[str] = None,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
        reasoning_effort: Optional[str] = None,
        stop: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """One whole realtime answer: :meth:`stream_chat`, collected."""
        content: List[str] = []
        reasoning: List[str] = []
        usage: Dict[str, Any] = {}
        finish = "unknown"
        served = model or self._model
        async for chunk in self.stream_chat(messages, model=model, max_tokens=max_tokens,
                                            temperature=temperature, reasoning_effort=reasoning_effort,
                                            stop=stop):
            served = chunk.get("model") or served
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
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)
        return {
            "content": "".join(content),
            "reasoning_content": "".join(reasoning),
            "model": served,
            "source": "doubleword",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": self._cost(input_tokens, output_tokens),
            "finish_reason": finish,
        }

    @staticmethod
    def _cost(input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * _INPUT_COST_PER_M / 1_000_000 +
                output_tokens * _OUTPUT_COST_PER_M / 1_000_000)

    def _account(self, usage: Dict[str, Any]) -> None:
        """Add one request's usage to the session totals."""
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens
        self._total_cost += self._cost(input_tokens, output_tokens)
        self._request_count += 1

    # ------------------------------------------------------------------
    # Batch plane
    # ------------------------------------------------------------------

    async def infer_batch(
        self,
        messages: List[Dict],
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
        timeout_s: float = 3600.0,
    ) -> Dict:
        """Submit a batch request and wait for completion (1h window): for
        work nobody is waiting on."""
        if not self._api_key:
            raise RuntimeError("DOUBLEWORD_API_KEY not set")

        request_id = f"trinity-{uuid.uuid4().hex[:12]}"

        # Build JSONL batch file (single request)
        batch_request = {
            "custom_id": request_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": self._model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        }

        try:
            return await asyncio.wait_for(
                self._submit_and_wait(batch_request, request_id),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            logger.error("[Doubleword] Batch timed out after %.0fs", timeout_s)
            return {"content": "", "error": "Doubleword batch timed out"}

    def is_model_loaded(self) -> bool:
        """Doubleword is always 'loaded' — it's a cloud API."""
        return bool(self._api_key)

    def loaded_model_name(self) -> str:
        return self._model

    # ------------------------------------------------------------------
    # Batch API flow
    # ------------------------------------------------------------------

    async def _submit_and_wait(
        self, batch_request: Dict, request_id: str,
    ) -> Dict:
        """Upload JSONL → create batch → poll → retrieve result."""
        session = await self._get_session()
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        # 1. Upload JSONL file
        jsonl_content = json.dumps(batch_request)

        # Use multipart upload for the file
        import aiohttp
        form = aiohttp.FormData()
        form.add_field(
            "file",
            jsonl_content.encode("utf-8"),
            filename=f"{request_id}.jsonl",
            content_type="application/jsonl",
        )
        form.add_field("purpose", "batch")

        async with session.post(
            f"{self._base_url}/files",
            headers={"Authorization": f"Bearer {self._api_key}"},
            data=form,
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"File upload failed ({resp.status}): {body}")
            file_data = await resp.json()
            file_id = file_data["id"]
            logger.info("[Doubleword] Uploaded batch file: %s", file_id)

        # 2. Create batch
        batch_payload = {
            "input_file_id": file_id,
            "endpoint": "/v1/chat/completions",
            "completion_window": _WINDOW,
        }
        async with session.post(
            f"{self._base_url}/batches",
            headers=headers,
            json=batch_payload,
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"Batch creation failed ({resp.status}): {body}")
            batch_data = await resp.json()
            batch_id = batch_data["id"]
            logger.info("[Doubleword] Batch created: %s (window=%s)", batch_id, _WINDOW)

        # 3. Poll until complete
        start = time.monotonic()
        while True:
            elapsed = time.monotonic() - start
            if elapsed > _MAX_WAIT:
                raise asyncio.TimeoutError(f"Batch {batch_id} exceeded max wait {_MAX_WAIT}s")

            async with session.get(
                f"{self._base_url}/batches/{batch_id}",
                headers=headers,
            ) as resp:
                status_data = await resp.json()
                status = status_data.get("status", "unknown")

            if status == "completed":
                output_file_id = status_data.get("output_file_id")
                logger.info(
                    "[Doubleword] Batch %s completed in %.1fs",
                    batch_id, time.monotonic() - start,
                )
                break
            elif status in ("failed", "expired", "cancelled"):
                raise RuntimeError(f"Batch {batch_id} {status}: {status_data}")
            else:
                logger.debug("[Doubleword] Batch %s status: %s (%.0fs)", batch_id, status, elapsed)
                await asyncio.sleep(_POLL_INTERVAL)

        # 4. Retrieve output
        async with session.get(
            f"{self._base_url}/files/{output_file_id}/content",
            headers=headers,
        ) as resp:
            output_text = await resp.text()

        # Parse JSONL output (single line for single request)
        for line in output_text.strip().split("\n"):
            if not line.strip():
                continue
            result = json.loads(line)
            if result.get("custom_id") == request_id:
                return self._extract_response(result)

        raise RuntimeError(f"Request {request_id} not found in batch output")

    def _extract_response(self, batch_result: Dict) -> Dict:
        """Extract content from a batch API response line."""
        response = batch_result.get("response", {})
        body = response.get("body", {})
        choices = body.get("choices", [])

        if not choices:
            return {"content": "", "error": "No choices in response"}

        message = choices[0].get("message", {})
        content = message.get("content", "")
        reasoning = message.get("reasoning_content", "")

        # Track usage
        usage = body.get("usage", {})
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        cost = self._cost(input_tokens, output_tokens)
        self._account(usage)

        logger.info(
            "[Doubleword] Response: %d input + %d output tokens ($%.6f). "
            "Session total: $%.6f across %d requests",
            input_tokens, output_tokens, cost,
            self._total_cost, self._request_count,
        )

        return {
            "content": content,
            "reasoning_content": reasoning,
            "model": self._model,
            "source": "doubleword",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost,
            "finish_reason": choices[0].get("finish_reason", "unknown"),
        }

    # ------------------------------------------------------------------
    # Fire-and-forget mode (for DPO scoring)
    # ------------------------------------------------------------------

    async def submit_batch(
        self,
        requests: List[Dict],
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
    ) -> str:
        """Submit multiple requests as a batch, return batch_id.

        Caller retrieves results later via retrieve_batch(batch_id).
        Use this for DPO scoring and other async workloads.
        """
        if not self._api_key:
            raise RuntimeError("DOUBLEWORD_API_KEY not set")

        session = await self._get_session()
        headers = {"Authorization": f"Bearer {self._api_key}"}

        # Build JSONL
        lines = []
        for i, req in enumerate(requests):
            lines.append(json.dumps({
                "custom_id": f"dpo-{uuid.uuid4().hex[:8]}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": self._model,
                    "messages": req.get("messages", []),
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
            }))

        jsonl_content = "\n".join(lines)

        import aiohttp
        form = aiohttp.FormData()
        form.add_field(
            "file",
            jsonl_content.encode("utf-8"),
            filename=f"batch-{uuid.uuid4().hex[:8]}.jsonl",
            content_type="application/jsonl",
        )
        form.add_field("purpose", "batch")

        async with session.post(f"{self._base_url}/files", headers=headers, data=form) as resp:
            file_data = await resp.json()
            file_id = file_data["id"]

        async with session.post(
            f"{self._base_url}/batches",
            headers={**headers, "Content-Type": "application/json"},
            json={"input_file_id": file_id, "endpoint": "/v1/chat/completions", "completion_window": _WINDOW},
        ) as resp:
            batch_data = await resp.json()

        batch_id = batch_data["id"]
        logger.info("[Doubleword] Batch submitted: %s (%d requests)", batch_id, len(requests))
        return batch_id

    async def retrieve_batch(self, batch_id: str) -> List[Dict]:
        """Retrieve results for a previously submitted batch."""
        session = await self._get_session()
        headers = {"Authorization": f"Bearer {self._api_key}"}

        async with session.get(f"{self._base_url}/batches/{batch_id}", headers=headers) as resp:
            status_data = await resp.json()

        if status_data.get("status") != "completed":
            return [{"status": status_data.get("status"), "batch_id": batch_id}]

        output_file_id = status_data.get("output_file_id")
        async with session.get(f"{self._base_url}/files/{output_file_id}/content", headers=headers) as resp:
            output_text = await resp.text()

        results = []
        for line in output_text.strip().split("\n"):
            if line.strip():
                results.append(self._extract_response(json.loads(line)))
        return results

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    async def _get_session(self):
        """Lazy-init aiohttp session."""
        if self._session is None or self._session.closed:
            import aiohttp
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self):
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "total_cost_usd": round(self._total_cost, 6),
            "request_count": self._request_count,
            "model": self._model,
        }
