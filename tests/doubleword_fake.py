"""A stand-in for an OpenAI-compatible streaming chat endpoint (Doubleword's
``/v1/chat/completions``, or another J-Prime's), speaking real SSE over HTTP.
Shared by the provider's tests and the upstream lanes' tests."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

from aiohttp import web


def chunk(**delta: Any) -> Dict[str, Any]:
    return {"id": "c1", "object": "chat.completion.chunk", "model": "served-model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


USAGE = {"id": "c1", "model": "served-model", "choices": [],
         "usage": {"prompt_tokens": 12, "completion_tokens": 3}}


class FakeChatEndpoint:
    """A stand-in for api.doubleword.ai/v1/chat/completions."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.auth: List[str] = []
        self.script: List[Any] = [chunk(reasoning_content="thinking"), chunk(content="rea"),
                                  chunk(content="dy"), USAGE]
        self.gap_s = 0.0
        self.reject_tier = False
        self.status = 200
        self.stall_after: int = -1

    async def handle(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.requests.append(body)
        self.auth.append(request.headers.get("Authorization", ""))
        if self.reject_tier and "service_tier" in body:
            return web.json_response({"error": {"message": "Unknown parameter: service_tier"}}, status=400)
        if self.status != 200:
            return web.json_response({"error": {"message": "insufficient credit"}}, status=self.status)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b": keep-alive\n\n")
        for index, item in enumerate(self.script):
            if index == self.stall_after:
                await asyncio.sleep(1.5)        # longer than the test's timeout
            await resp.write(f"data: {json.dumps(item)}\n\n".encode())
            if self.gap_s:
                await asyncio.sleep(self.gap_s)
        await resp.write(b"data: [DONE]\n\n")
        return resp


async def serve(fake: "FakeChatEndpoint"):
    """Start *fake* on a free loopback port. Returns ``(runner, base_url)``
    where base_url ends in ``/v1``; ``await runner.cleanup()`` stops it."""
    app = web.Application()
    app.router.add_post("/v1/chat/completions", fake.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}/v1"
