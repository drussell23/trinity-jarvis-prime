"""The control routes change what J-Prime serves, so they take a credential.

Pinned from both sides: a request without the token, or with a wrong one,
changes nothing; the right token gets through; reading and inference never
need it; and the secret never appears in a log line or a response.
"""
from __future__ import annotations

import logging
import os
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jarvis_prime.engine import control_auth
from jarvis_prime.engine.app import create_app
from jarvis_prime.engine.engine_pool import EngineConfig, EnginePool
from jarvis_prime.engine.gpu import GpuMemory
from jarvis_prime.engine.model_store import DeclaredModels, ModelStore, OllamaManifestStore

#: Every mutating control route, with a body its handler accepts.
CONTROL = [
    ("/v1/lease/acquire", {"holder": "t", "ttl_s": 1}),
    ("/v1/lease/renew", {"token": "x"}),
    ("/v1/lease/release", {"token": "x"}),
    ("/v1/adapters/m:1/publish", None),
    ("/v1/adapters/m:1/rollback", None),
    ("/v1/adapters/m:1/reject", {"version": "v"}),
    ("/v1/adapters/m:1/activate", {"version": "v"}),
    ("/v1/models/m:1/evaluation", {"on": True}),
    ("/v1/models/m:1/unload", None),
]

#: POST routes that read or generate. They stay open: O+V and every
#: Ollama-compatible client call them without a credential.
OPEN_POSTS = {"/api/show", "/api/chat", "/api/generate", "/v1/chat/completions",
              "/v1/completions", "/v1/models/{name:path}/tokenize"}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(control_auth.ENV_TOKEN, raising=False)
    monkeypatch.delenv(control_auth.ENV_TOKEN_FILE, raising=False)


def _pool(tmp_path: Path) -> EnginePool:
    (tmp_path / "om").mkdir(exist_ok=True)
    cfg = EngineConfig(binary=Path("llama-server"), state_dir=tmp_path / "state", parallel=1)
    return EnginePool(ModelStore(DeclaredModels(tmp_path / "none.yaml"), OllamaManifestStore(tmp_path / "om")),
                      cfg, gpu_probe=lambda: GpuMemory("fake", 32000, 0))


def _post(c, path, body, headers=None):
    if body is None:
        return c.post(path, content=b"", headers=headers or {})
    return c.post(path, json=body, headers=headers or {})


def _token(tmp_path: Path) -> str:
    return (tmp_path / "state" / control_auth.TOKEN_FILE_NAME).read_text().strip()


def test_first_start_creates_a_private_token_file(tmp_path):
    create_app(_pool(tmp_path))
    f = tmp_path / "state" / control_auth.TOKEN_FILE_NAME
    assert f.is_file() and _token(tmp_path)
    if os.name != "nt":
        assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert not [p for p in f.parent.iterdir() if p.name.startswith(".")], "temp file left behind"


def test_a_restart_keeps_the_same_token(tmp_path):
    create_app(_pool(tmp_path))
    first = _token(tmp_path)
    create_app(_pool(tmp_path))
    assert _token(tmp_path) == first


@pytest.mark.parametrize("path,body", CONTROL)
def test_no_token_changes_nothing(tmp_path, path, body):
    with TestClient(create_app(_pool(tmp_path))) as c:
        r = _post(c, path, body)
        assert r.status_code == 401, (path, r.text)
        assert r.headers.get("www-authenticate") == "Bearer"
        assert c.get("/v1/lease").json()["state"] != "draining"


@pytest.mark.parametrize("path,body", CONTROL)
def test_a_wrong_token_changes_nothing(tmp_path, path, body):
    with TestClient(create_app(_pool(tmp_path))) as c:
        for bad in ("Bearer nope", f"Basic {_token(tmp_path)}", "Bearer", _token(tmp_path)):
            assert _post(c, path, body, {"Authorization": bad}).status_code == 401, (path, bad)


@pytest.mark.parametrize("path,body", CONTROL)
def test_the_right_token_reaches_the_handler(tmp_path, path, body):
    # raise_server_exceptions=False: past the gate a handler may fail for its
    # own reasons on a host with no GPU (the lease cannot measure VRAM); the
    # point is that it RAN.
    with TestClient(create_app(_pool(tmp_path)), raise_server_exceptions=False) as c:
        r = _post(c, path, body, {"Authorization": f"Bearer {_token(tmp_path)}"})
        # Past the gate the handler answers for itself (an unknown model is a
        # 404, a bad lease token a 409, a refused adapter a 422) -- never 401/503.
        assert r.status_code not in (401, 503), (path, r.status_code, r.text)


def test_reads_and_inference_need_no_token(tmp_path):
    with TestClient(create_app(_pool(tmp_path))) as c:
        for path in ("/v1/lease", "/v1/adapters/m:1", "/health", "/api/tags", "/api/ps",
                     "/v1/models", "/api/version", "/v1/control", "/"):
            assert c.get(path).status_code == 200, path
        assert c.post("/api/show", json={"model": "nope"}).status_code == 404


def test_every_other_post_route_is_gated(tmp_path):
    """A new mutating route must not ship open by accident: every POST is
    either a declared read/inference route or carries the control gate."""
    app = create_app(_pool(tmp_path))
    for route in app.routes:
        methods = getattr(route, "methods", set()) or set()
        if "POST" not in methods or route.path in OPEN_POSTS:
            continue
        names = {getattr(d.call, "__name__", "") for d in route.dependant.dependencies}
        assert "_require_control" in names, f"{route.path} is a POST with no control gate"


def test_an_operator_token_from_the_environment_wins(tmp_path, monkeypatch):
    monkeypatch.setenv(control_auth.ENV_TOKEN, "operator-chosen-token")
    with TestClient(create_app(_pool(tmp_path))) as c:
        assert c.get("/v1/control").json()["source"] == "env"
        assert c.post("/v1/models/m:1/unload",
                      headers={"Authorization": "Bearer operator-chosen-token"}).status_code == 200
        assert c.post("/v1/models/m:1/unload").status_code == 401
    assert not (tmp_path / "state" / control_auth.TOKEN_FILE_NAME).exists()


def test_an_explicit_token_file_is_used(tmp_path, monkeypatch):
    f = tmp_path / "elsewhere" / "tok"
    monkeypatch.setenv(control_auth.ENV_TOKEN_FILE, str(f))
    with TestClient(create_app(_pool(tmp_path))) as c:
        assert c.get("/v1/control").json()["token_file"] == str(f)
        tok = f.read_text().strip()
        assert c.post("/v1/models/m:1/unload", headers={"Authorization": f"Bearer {tok}"}).status_code == 200


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_token_file_others_can_read_refuses_every_change(tmp_path):
    f = tmp_path / "state" / control_auth.TOKEN_FILE_NAME
    f.parent.mkdir(parents=True)
    f.write_text("leaked\n")
    f.chmod(0o644)
    with TestClient(create_app(_pool(tmp_path))) as c:
        r = c.post("/v1/models/m:1/unload", headers={"Authorization": "Bearer leaked"})
        assert r.status_code == 503 and "readable by other users" in r.json()["error"]
        assert c.get("/health").status_code == 200, "inference side keeps serving"


@pytest.mark.parametrize("content", ["", "   \n"])
def test_an_empty_token_file_refuses_and_is_not_overwritten(tmp_path, content):
    f = tmp_path / "state" / control_auth.TOKEN_FILE_NAME
    f.parent.mkdir(parents=True)
    f.write_text(content)
    f.chmod(0o600)
    with TestClient(create_app(_pool(tmp_path))) as c:
        assert c.post("/v1/models/m:1/unload", headers={"Authorization": "Bearer "}).status_code == 503
    assert f.read_text() == content


def test_an_unwritable_state_dir_refuses_changes(tmp_path, monkeypatch):
    monkeypatch.setenv(control_auth.ENV_TOKEN_FILE, str(tmp_path / "file-not-dir" / "tok"))
    (tmp_path / "file-not-dir").write_text("x")
    with TestClient(create_app(_pool(tmp_path))) as c:
        assert c.post("/v1/models/m:1/unload").status_code == 503
        assert c.get("/v1/control").json()["available"] is False


def test_the_secret_never_reaches_a_log_or_a_response(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    with TestClient(create_app(_pool(tmp_path))) as c:
        tok = _token(tmp_path)
        bodies = [c.get(p).text for p in ("/v1/control", "/health", "/v1/lease")]
        bodies.append(c.post("/v1/models/m:1/unload", headers={"Authorization": "Bearer wrong"}).text)
        bodies.append(c.post("/v1/models/m:1/unload", headers={"Authorization": f"Bearer {tok}x"}).text)
    assert not [b for b in bodies if tok in b]
    assert not [r for r in caplog.records if tok in r.getMessage()]
    assert "control_token" in caplog.text, "the PATH is logged so the operator can find it"


def test_resolve_never_raises(tmp_path):
    cred = control_auth.resolve(tmp_path, environ={control_auth.ENV_TOKEN_FILE: "\0bad"})
    assert cred.available is False and cred.reason
    assert cred.verify("anything") is False
    held = control_auth.resolve(tmp_path, environ={control_auth.ENV_TOKEN: "s3cr3t-value"})
    assert held.verify("s3cr3t-value") and "s3cr3t-value" not in repr(held)
    assert "s3cr3t-value" not in str(held.describe())
