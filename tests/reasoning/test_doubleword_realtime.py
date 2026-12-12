"""Doubleword answers the Mind in real time (server-sent events).

Until 2026-11-11 the provider was batch-only -- "for real-time interactive
tasks, use Claude or local models" -- so the Mind could not answer a person
through Doubleword. These tests drive the provider against a local HTTP
server that speaks Doubleword's wire format: real sockets, real SSE.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List

import pytest
from jarvis_prime.reasoning import doubleword_provider as dw
from jarvis_prime.reasoning.doubleword_provider import DoublewordError, DoublewordModelProvider
from tests.doubleword_fake import FakeChatEndpoint, chunk as _chunk, serve

MESSAGES = [{"role": "user", "content": "Reply with the single word: ready"}]


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    for name in ("DOUBLEWORD_MODE", "DOUBLEWORD_RT_SERVICE_TIER", "DOUBLEWORD_REASONING_EFFORT",
                 "DOUBLEWORD_FIRST_TOKEN_TIMEOUT_S", "DOUBLEWORD_STREAM_IDLE_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    dw._TIER_REJECTED.clear()


@pytest.fixture
async def upstream():
    fake = FakeChatEndpoint()
    runner, base_url = await serve(fake)
    provider = DoublewordModelProvider(api_key="test-key", model="fast-model",
                                       base_url=base_url)
    try:
        yield fake, provider
    finally:
        await provider.close()
        await runner.cleanup()


# -- streaming ---------------------------------------------------------------------------

async def test_chunks_arrive_as_they_are_sent_not_at_the_end(upstream):
    fake, provider = upstream
    fake.gap_s = 0.15
    t0, arrivals = time.monotonic(), []
    async for chunk in provider.stream_chat(MESSAGES, max_tokens=32):
        arrivals.append(time.monotonic() - t0)
    assert len(arrivals) == 4
    assert arrivals[0] < 0.1 and arrivals[-1] - arrivals[0] > 0.3      # streamed, not buffered


async def test_the_request_is_a_realtime_one(upstream):
    fake, provider = upstream
    [c async for c in provider.stream_chat(MESSAGES, max_tokens=32, temperature=0.0)]
    (body,) = fake.requests
    assert body["stream"] is True and body["service_tier"] == "priority"
    assert body["stream_options"] == {"include_usage": True}
    assert body["model"] == "fast-model" and body["max_tokens"] == 32 and body["messages"] == MESSAGES
    assert fake.auth == ["Bearer test-key"]
    assert "reasoning_effort" not in body                              # only when configured


async def test_reasoning_effort_and_tier_are_configuration(upstream, monkeypatch):
    fake, provider = upstream
    monkeypatch.setenv("DOUBLEWORD_REASONING_EFFORT", "none")
    monkeypatch.setenv("DOUBLEWORD_RT_SERVICE_TIER", "")
    await provider.chat(MESSAGES)
    await provider.chat(MESSAGES, reasoning_effort="high", model="deep-model")
    first, second = fake.requests
    assert first["reasoning_effort"] == "none" and "service_tier" not in first
    assert second["reasoning_effort"] == "high" and second["model"] == "deep-model"


async def test_chat_collects_the_answer_and_keeps_reasoning_apart(upstream):
    _, provider = upstream
    answer = await provider.chat(MESSAGES)
    assert answer["content"] == "ready" and answer["reasoning_content"] == "thinking"
    assert answer["source"] == "doubleword" and answer["model"] == "served-model"
    assert (answer["input_tokens"], answer["output_tokens"]) == (12, 3)
    assert provider.stats["request_count"] == 1 and provider.stats["total_output_tokens"] == 3


# -- the tier parameter is learned, not assumed ---------------------------------------------

async def test_an_endpoint_that_rejects_the_tier_is_asked_once_without_it_and_remembered(upstream):
    fake, provider = upstream
    fake.reject_tier = True
    assert (await provider.chat(MESSAGES))["content"] == "ready"
    assert ["service_tier" in r for r in fake.requests] == [True, False]
    await provider.chat(MESSAGES)                                       # remembered: no rejected attempt
    assert ["service_tier" in r for r in fake.requests] == [True, False, False]
    await provider.chat(MESSAGES, model="other-model")                  # per model, not global
    assert "service_tier" in fake.requests[3]


# -- faults ------------------------------------------------------------------------------------

async def test_a_refusal_is_an_error_with_its_status_never_an_empty_answer(upstream):
    fake, provider = upstream
    fake.status = 402
    with pytest.raises(DoublewordError) as caught:
        await provider.chat(MESSAGES)
    assert caught.value.status == 402 and "insufficient credit" in caught.value.body
    assert len(fake.requests) == 1                                      # not retried as a tier rejection


async def test_a_stream_that_never_starts_is_a_fault(upstream, monkeypatch):
    fake, provider = upstream
    fake.stall_after = 0
    monkeypatch.setenv("DOUBLEWORD_FIRST_TOKEN_TIMEOUT_S", "0.2")
    t0 = time.monotonic()
    with pytest.raises(DoublewordError, match="no first chunk within"):
        await provider.chat(MESSAGES)
    assert time.monotonic() - t0 < 5


async def test_a_stream_that_stalls_midway_is_a_fault_after_what_arrived(upstream, monkeypatch):
    fake, provider = upstream
    fake.stall_after = 2
    monkeypatch.setenv("DOUBLEWORD_STREAM_IDLE_TIMEOUT_S", "0.2")
    seen = []
    with pytest.raises(DoublewordError, match="no next chunk within"):
        async for chunk in provider.stream_chat(MESSAGES):
            seen.append(chunk)
    assert len(seen) == 2


async def test_an_error_event_in_the_stream_is_raised(upstream):
    fake, provider = upstream
    fake.script = [_chunk(content="re"), {"error": {"message": "upstream overloaded"}}]
    with pytest.raises(DoublewordError, match="upstream overloaded"):
        await provider.chat(MESSAGES)


async def test_an_unreachable_endpoint_is_a_transport_fault():
    provider = DoublewordModelProvider(api_key="k", base_url="http://127.0.0.1:9/v1")
    try:
        with pytest.raises(DoublewordError, match="transport fault"):
            await provider.chat(MESSAGES)
    finally:
        await provider.close()


async def test_no_key_is_refused_before_any_request():
    provider = DoublewordModelProvider(api_key="", base_url="http://127.0.0.1:9/v1")
    provider._api_key = ""
    with pytest.raises(DoublewordError, match="DOUBLEWORD_API_KEY not set"):
        await provider.chat(MESSAGES)


# -- infer: realtime by default, batch by declaration -----------------------------------------

async def test_infer_answers_in_real_time_by_default(upstream):
    fake, provider = upstream
    answer = await provider.infer(MESSAGES, max_tokens=16)
    assert answer["content"] == "ready" and fake.requests[0]["stream"] is True


async def test_infer_reports_a_fault_the_way_the_reasoning_graph_expects(upstream):
    fake, provider = upstream
    fake.status = 500
    answer = await provider.infer(MESSAGES)
    assert answer["content"] == "" and "HTTP 500" in answer["error"]


async def test_the_batch_plane_is_still_there_by_declaration(upstream, monkeypatch):
    _, provider = upstream
    called = {}

    async def batch(messages, max_tokens, temperature, timeout_s):
        called.update(max_tokens=max_tokens, timeout_s=timeout_s)
        return {"content": "from batch"}
    monkeypatch.setattr(provider, "infer_batch", batch)
    monkeypatch.setenv("DOUBLEWORD_MODE", "batch")
    assert (await provider.infer(MESSAGES, max_tokens=64))["content"] == "from batch"
    assert called == {"max_tokens": 64, "timeout_s": 3600.0}
