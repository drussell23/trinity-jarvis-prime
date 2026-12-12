"""J-Prime presents ONE Reactor credential, and a refused write keeps its data."""
from __future__ import annotations

import asyncio
import logging
import time

import pytest

from jarvis_prime.core import reactor_credential as rc

KEY = "reactor-test-key"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(rc.ENV_API_KEY, raising=False)
    monkeypatch.delenv(rc.LEGACY_ENV_API_KEY, raising=False)
    rc.reset_for_tests()
    yield
    rc.reset_for_tests()


def test_the_canonical_name_matches_reactor_and_jarvis():
    assert rc.ENV_API_KEY == "REACTOR_CORE_API_KEY"


def test_lookup_prefers_the_canonical_name_then_the_legacy_one(monkeypatch):
    assert rc.auth_headers() == {}
    monkeypatch.setenv(rc.LEGACY_ENV_API_KEY, "old")
    assert rc.api_key() == "old"
    monkeypatch.setenv(rc.ENV_API_KEY, f" {KEY} ")
    assert rc.auth_headers() == {"Authorization": f"Bearer {KEY}"}


def test_the_bridge_config_uses_the_shared_lookup(monkeypatch):
    monkeypatch.setenv(rc.ENV_API_KEY, KEY)

    async def go():   # the bridge module binds asyncio primitives at import (3.9)
        from jarvis_prime.core.reactor_core_bridge import ReactorCoreConfig
        return ReactorCoreConfig().api_key
    assert asyncio.run(go()) == KEY


# -- the correction stream ---------------------------------------------------

class _Resp:
    def __init__(self, status):
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _Client:
    def __init__(self, status):
        self.status, self.calls = status, []

    def post(self, url, json=None, headers=None):
        self.calls.append(dict(headers or {}))
        return _Resp(self.status)


def _emit(tmp_path, status):
    """Build and run inside one loop: on Python 3.9 the emitter's asyncio
    primitives bind to the loop current at construction."""
    async def go():
        em = _emitter(tmp_path, status)
        return em, await em._emit_batch([_correction()])
    return asyncio.run(go())


def _emitter(tmp_path, status):
    from jarvis_prime.core.correction_emitter import CorrectionEmitter, CorrectionEmitterConfig
    cfg = CorrectionEmitterConfig(max_retries=3, retry_base_delay=0.0,
                                  queue_dir=str(tmp_path / "q"))
    em = CorrectionEmitter(cfg)
    em._http_client = _Client(status)
    return em


def _correction():
    from jarvis_prime.core.correction_emitter import Correction, CorrectionType
    return Correction(correction_id="c1", original_prompt="p", original_response="a",
                      corrected_response="b", correction_type=CorrectionType.FACTUAL_ERROR,
                      timestamp=time.time())


def test_corrections_present_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv(rc.ENV_API_KEY, KEY)
    em, ok = _emit(tmp_path, 200)
    assert ok is True
    assert em._http_client.calls[0]["Authorization"] == f"Bearer {KEY}"


@pytest.mark.parametrize("status", sorted(rc.REFUSAL_STATUSES))
def test_a_refused_correction_is_not_retried_and_is_explained(tmp_path, caplog, status):
    caplog.set_level(logging.WARNING)
    em, ok = _emit(tmp_path, status)
    assert ok is False
    assert len(em._http_client.calls) == 1
    assert rc.ENV_API_KEY in caplog.text and KEY not in caplog.text


# -- the experience upload ---------------------------------------------------

class _SessionResp(_Resp):
    async def json(self):
        return {"accepted": 1}

    async def text(self):
        return "refused"


class _Session:
    instances: list = []

    def __init__(self, headers=None, **_):
        self.headers, self.posts = dict(headers or {}), []
        self.status = {"batch": 404, "stream": 401}
        _Session.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def post(self, url, json=None):
        self.posts.append(url)
        return _SessionResp(self.status["batch" if url.endswith("/batch") else "stream"])


def test_the_upload_presents_the_key_and_stops_at_the_first_refusal(monkeypatch, caplog):
    import aiohttp
    monkeypatch.setenv(rc.ENV_API_KEY, KEY)
    monkeypatch.setattr(aiohttp, "ClientSession", _Session)
    _Session.instances.clear()
    caplog.set_level(logging.WARNING)
    items = [{"instruction": f"i{n}", "output": "o"} for n in range(5)]

    async def go():
        from jarvis_prime.core import reactor_core_bridge as rb
        bridge = rb.ReactorCoreBridge(rb.ReactorCoreConfig(
            communication_method=rb.CommunicationMethod.REST_API, api_url="http://r"))
        return await bridge.upload_training_data(data=items, data_type="instructions")
    assert asyncio.run(go()) is False
    (session,) = _Session.instances
    assert session.headers["Authorization"] == f"Bearer {KEY}"
    assert len([u for u in session.posts if u.endswith("/stream")]) == 1
    assert "differ" in caplog.text and KEY not in caplog.text
