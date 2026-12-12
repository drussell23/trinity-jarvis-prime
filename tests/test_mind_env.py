"""The Mind's own .env is the authority for what it defines.

2026-11-11: the Body's kernel started the Mind carrying ``DOUBLEWORD_MODEL``
from its own env files -- a model Doubleword shut down on 30 October. The
loader let the inherited value win ("the real environment always wins"), the
Mind asked Doubleword for a retired model, and every answer was HTTP 410.
A launcher starts the Mind; it does not configure it.
"""
from __future__ import annotations

from jarvis_prime.serving.mind_env import ENV_FILE_VAR, load_mind_env


def _env_file(tmp_path, text):
    (tmp_path / ".env").write_text(text)
    return tmp_path


def test_the_minds_file_replaces_what_the_launcher_carried(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_FILE_VAR, raising=False)
    monkeypatch.setenv("DOUBLEWORD_MODEL", "retired/model")               # inherited from the kernel
    monkeypatch.delenv("DOUBLEWORD_REASONING_EFFORT", raising=False)
    result = load_mind_env(_env_file(tmp_path, "# comment\nDOUBLEWORD_MODEL=fast/model\nDOUBLEWORD_REASONING_EFFORT=none\n"))
    import os
    assert os.environ["DOUBLEWORD_MODEL"] == "fast/model"
    assert os.environ["DOUBLEWORD_REASONING_EFFORT"] == "none"
    assert result == {"set": ["DOUBLEWORD_REASONING_EFFORT"], "replaced": ["DOUBLEWORD_MODEL"]}


def test_what_the_file_does_not_define_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_FILE_VAR, raising=False)
    monkeypatch.setenv("JARVIS_PRIME_UPSTREAM_LANES", "gcp")
    load_mind_env(_env_file(tmp_path, "DOUBLEWORD_MODEL=fast/model\n"))
    import os
    assert os.environ["JARVIS_PRIME_UPSTREAM_LANES"] == "gcp"


def test_it_reports_names_never_values(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_FILE_VAR, raising=False)
    monkeypatch.delenv("DOUBLEWORD_API_KEY", raising=False)
    result = load_mind_env(_env_file(tmp_path, "DOUBLEWORD_API_KEY=sk-very-secret\n"))
    assert result == {"set": ["DOUBLEWORD_API_KEY"], "replaced": []} and "sk-very-secret" not in str(result)


def test_another_file_can_be_named_and_a_missing_one_loads_nothing(tmp_path, monkeypatch):
    other = tmp_path / "other.env"
    other.write_text("DOUBLEWORD_MODEL=deep/model\n")
    monkeypatch.setenv(ENV_FILE_VAR, str(other))
    monkeypatch.setenv("DOUBLEWORD_MODEL", "x")
    load_mind_env(_env_file(tmp_path, "DOUBLEWORD_MODEL=fast/model\n"))
    import os
    assert os.environ["DOUBLEWORD_MODEL"] == "deep/model"
    monkeypatch.setenv(ENV_FILE_VAR, str(tmp_path / "nothing-here"))
    assert load_mind_env(tmp_path) == {"set": [], "replaced": []}
    assert os.environ["DOUBLEWORD_MODEL"] == "deep/model"                  # untouched


def test_the_same_value_is_not_reported_as_replaced(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_FILE_VAR, raising=False)
    monkeypatch.setenv("DOUBLEWORD_MODEL", "fast/model")
    assert load_mind_env(_env_file(tmp_path, "DOUBLEWORD_MODEL=fast/model\n")) == {"set": [], "replaced": []}


# -- the configuration is part of what the Mind runs (2026-11-15) ----------------------------------------

def test_the_applied_file_is_reported_in_the_code_identity(tmp_path, monkeypatch):
    """The Body replaces a Mind whose code OR settings changed after it
    started; it can only judge the settings if the Mind says which file it
    applied (the vision roster lives in this .env, not in tracked code)."""
    from jarvis_prime.engine.code_identity import code_identity
    from jarvis_prime.serving import mind_env

    monkeypatch.delenv(ENV_FILE_VAR, raising=False)
    monkeypatch.setitem(mind_env._APPLIED, "path", None)
    assert mind_env.applied_files() == [] and code_identity()["config"] == []
    load_mind_env(_env_file(tmp_path, "DOUBLEWORD_VISION_ROLES={}\n"))
    applied = str((tmp_path / ".env").resolve())
    assert mind_env.applied_files() == [applied]
    identity = code_identity()
    assert identity["config"] == [applied] and identity["pid"] and identity["root"]


def test_no_file_applied_reports_none(tmp_path, monkeypatch):
    from jarvis_prime.serving import mind_env

    monkeypatch.setitem(mind_env._APPLIED, "path", None)
    monkeypatch.setenv(ENV_FILE_VAR, str(tmp_path / "absent.env"))
    load_mind_env(tmp_path)
    assert mind_env.applied_files() == []


def test_the_server_answers_with_the_one_code_identity():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "run_server.py").read_text()
    version = src[src.index('@app.get("/api/version")'):src.index('@app.get("/api/tags")')]
    assert "from jarvis_prime.engine.code_identity import code_identity" in version
    assert '"code": await asyncio.to_thread(code_identity)' in version
