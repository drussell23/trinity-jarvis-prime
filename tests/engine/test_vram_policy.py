"""Host-safe VRAM policy: reserve split, joint solver, post-load step-down,
lease-client parity, and the launcher's stale-shell immunity.

Incident 2026-12-04: J-Prime left 2.2 GiB free on a GPU-PV-shared RTX 5090
and the physical host's own monitor flickered green. Every test here pins a
property that incident showed was missing.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from jarvis_prime.engine import vram_policy as vp

REPO = Path(__file__).resolve().parents[2]
MODELS = [("big:q6", "/m/q6.gguf"), ("big:q4", "/m/q4.gguf")]
BASE = ["-b", "4096", "-kvu", "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "3", "-lm", "dio", "-cram", "1024", "-np", "3", "-c", "9999"]


def _policy(**kw) -> vp.Policy:
    base = dict(host_profile=vp.PROFILE_SHARED, wddm_floor_mib=1000, host_shared_reserve_mib=5000,
                stream_display_reserve_mib=1000, min_ctx_per_slot=16384, target_ctx_per_slot=32768,
                max_slots=3, default_draft_overhead_mib=3000)
    base.update(kw)
    return vp.Policy(**base)


class Card:
    """A fake llama-fit-params: weights per model, KV MiB per 1K tokens per
    KV type, and a live free figure. Returns the largest -c (multiple of
    256) leaving ``margin`` free, or None -- like the real tool."""

    def __init__(self, free: int, weights: Dict[str, int], kv_per_k: Dict[str, float]) -> None:
        self.free, self.weights, self.kv_per_k = free, weights, kv_per_k
        self.calls: List[tuple] = []

    def __call__(self, rung: vp.Rung, args: List[str], margin: int) -> Optional[int]:
        self.calls.append((rung, tuple(args), margin))
        assert "--spec-type" not in args and "-kvu" not in args and "-cram" not in args
        room = self.free - margin - self.weights[rung.model]
        if room <= 0:
            return None
        return int(room / self.kv_per_k[rung.kv] * 1024) // 256 * 256


def _ladder(models=MODELS, policy: Optional[vp.Policy] = None, mtp=True) -> List[vp.Rung]:
    p = policy or _policy()
    return vp.build_ladder(models, max_slots=p.max_slots, kv_ladder=p.kv_ladder,
                           mtp_available=mtp, shed_order=p.shed_order)


def _solve(card: Card, *, policy=None, streaming=True, cal=None, **kw) -> vp.Plan:
    p = policy or _policy()
    reserve = vp.resolve_reserve(p, streaming=streaming)
    return vp.solve(kw.pop("ladder", None) or _ladder(policy=p), policy=p, reserve=reserve,
                    free_now_mib=card.free, base_args=BASE, cal=cal or {}, fit=card, **kw)


# ------------------------------------------------------------------ reserve
def test_shared_host_reserve_holds_with_no_stream():
    """The host's desktop is protected even when nobody is streaming."""
    r = vp.resolve_reserve(_policy(), streaming=False)
    assert r.host_shared_mib == 5000 and r.stream_mib == 0 and r.total_mib == 6000


def test_stream_reserve_adds_on_top():
    assert vp.resolve_reserve(_policy(), streaming=True).total_mib == 7000


def test_dedicated_host_has_no_shared_reserve():
    r = vp.resolve_reserve(_policy(host_profile=vp.PROFILE_DEDICATED), streaming=False)
    assert r.total_mib == 1000 and r.host_shared_mib == 0


def test_auto_profile_detects_gpupv_guest(tmp_path: Path):
    (tmp_path / "System32/HostDriverStore/FileRepository/nv_dispi.inf_amd64_abc").mkdir(parents=True)
    assert vp.detect_host_profile([str(tmp_path)]) == vp.PROFILE_SHARED
    assert vp.detect_host_profile([str(tmp_path / "nope")]) == vp.PROFILE_DEDICATED


def test_streaming_detection_and_unknown_is_streaming():
    p = _policy()
    assert vp.detect_streaming(p, ["explorer", "sunshine"]) is True
    assert vp.detect_streaming(p, ["explorer"]) is False
    assert vp.detect_streaming(p, None) is True or vp.running_process_names() is not None


def test_policy_file_then_env_override(tmp_path: Path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"host_shared_reserve_mib": 4096, "kv_ladder": ["q8_0"], "_doc": "x"}))
    p = vp.load_policy(f, env={"JPRIME_HOST_SHARED_RESERVE_MIB": "6144", "JPRIME_SHED_ORDER": "kv,slots,mtp,model"})
    assert p.host_shared_reserve_mib == 6144 and p.kv_ladder == ("q8_0",)
    assert p.shed_order == ("kv", "slots", "mtp", "model")


def test_repo_policy_file_loads():
    p = vp.load_policy(vp.DEFAULT_POLICY_PATH, env={})
    assert p.host_shared_reserve_mib > 0 and p.min_ctx_per_slot <= p.target_ctx_per_slot


@pytest.mark.parametrize("bad", [{"shed_order": ["slots", "kv"]}, {"min_ctx_per_slot": 99999},
                                 {"host_profile": "cloud"}, {"lease_on_breach": "ignore"}, {"kv_ladder": []}])
def test_policy_rejects_nonsense(tmp_path: Path, bad):
    f = tmp_path / "p.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        vp.load_policy(f, env={})


def test_engine_headroom_is_the_reserve_unless_pinned(monkeypatch):
    monkeypatch.setenv("JPRIME_ENGINE_VRAM_HEADROOM_MIB", "777")
    assert vp.engine_headroom_mib() == 777
    monkeypatch.delenv("JPRIME_ENGINE_VRAM_HEADROOM_MIB")
    monkeypatch.setenv("JPRIME_HOST_PROFILE", vp.PROFILE_SHARED)
    monkeypatch.setattr(vp, "detect_streaming", lambda policy, names=None: False)
    pol = vp.load_policy()
    assert vp.engine_headroom_mib() == pol.wddm_floor_mib + pol.host_shared_reserve_mib


def test_engine_config_admission_uses_the_reserve(monkeypatch):
    from jarvis_prime.engine.engine_pool import EngineConfig
    monkeypatch.delenv("JPRIME_ENGINE_VRAM_HEADROOM_MIB", raising=False)
    monkeypatch.setattr(vp, "engine_headroom_mib", lambda: 4242)
    assert EngineConfig(binary=Path("x")).vram_headroom_mib == 4242


# ------------------------------------------------------------------- ladder
def test_ladder_sheds_slots_then_kv_then_mtp_then_model():
    lad = _ladder()
    assert [(r.slots, r.kv, r.mtp, r.model) for r in lad[:4]] == [
        (3, "q8_0", True, "big:q6"), (2, "q8_0", True, "big:q6"), (1, "q8_0", True, "big:q6"),
        (3, "q4_0", True, "big:q6")]
    assert lad[6].mtp is False and lad[6].model == "big:q6"
    assert lad[12].model == "big:q4" and lad[12].slots == 3 and lad[12].mtp
    assert len(lad) == 3 * 2 * 2 * 2


def test_ladder_without_draft_has_no_mtp_rungs():
    assert all(not r.mtp for r in _ladder(mtp=False))


def test_rung_args_matched_kv_and_plan_owned_flags():
    on = vp.rung_args(BASE, kv="q4_0", mtp=True)
    off = vp.rung_args(BASE, kv="q4_0", mtp=False)
    for args in (on, off):
        assert args[-4:] == ["-ctk", "q4_0", "-ctv", "q4_0"]
        assert args.count("-ctk") == 1 and "-np" not in args and "-c" not in args
    assert "--spec-type" in on and "draft-mtp" in on
    assert "--spec-type" not in off and "--spec-draft-n-max" not in off and "3" not in off
    fit = vp.fit_args(on)
    assert "--spec-type" not in fit and "-kvu" not in fit and "-cram" not in fit and "dio" in fit


def test_uses_draft():
    assert vp.uses_draft(BASE)
    assert not vp.uses_draft(["--spec-type", "none"])
    assert vp.uses_draft(["-md", "x.gguf"])


# ------------------------------------------------------------------- solver
def test_incident_config_is_refused_at_three_slots_and_sheds_to_a_safe_plan():
    """Q6_K + MTP + 3 slots was the incident. With the host reserve it may not
    run; the solver keeps 32K per slot and gives up MTP instead."""
    card = Card(free=28000, weights={"big:q6": 19500, "big:q4": 15000}, kv_per_k={"q8_0": 36, "q4_0": 19})
    plan = _solve(card)
    assert plan.ok and plan.ctx_per_slot == 32768
    assert plan.rung["model"] == "big:q6" and not plan.rung["mtp"] and plan.rung["slots"] == 1
    assert plan.rung["kv"] == "q8_0"
    assert all(c[2] >= 7000 for c in card.calls)           # never asked for less than the reserve


def test_target_rung_beats_earlier_minimum_rung():
    """A rung reaching only the minimum is not taken while a later one reaches the target."""
    card = Card(free=28000, weights={"big:q6": 19500, "big:q4": 15000}, kv_per_k={"q8_0": 36, "q4_0": 19})
    plan = _solve(card)
    # slots=2 q8 no-MTP gave ~16K/slot (>= minimum) but slots=1 reaches target: target wins.
    assert plan.rung["slots"] == 1 and "meets target" in plan.reason


def test_minimum_is_accepted_when_target_is_unreachable():
    card = Card(free=28000, weights={"big:q6": 20200, "big:q4": 20200}, kv_per_k={"q8_0": 36, "q4_0": 36})
    plan = _solve(card, ladder=_ladder(models=MODELS[:1], mtp=False))
    assert plan.ok and 16384 <= plan.ctx_per_slot < 32768 and "above minimum" in plan.reason


def test_leaner_quant_keeps_mtp_when_order_prefers_it():
    order = ("slots", "kv", "model", "mtp")
    p = _policy(shed_order=order)
    card = Card(free=28000, weights={"big:q6": 22400, "big:q4": 16500}, kv_per_k={"q8_0": 36, "q4_0": 19})
    plan = _solve(card, policy=p, ladder=_ladder(policy=p))
    assert plan.ok and plan.rung["model"] == "big:q4" and plan.rung["mtp"]


def test_ctx_is_capped_at_target_leaving_extra_room_free():
    card = Card(free=31000, weights={"big:q6": 10000, "big:q4": 9000}, kv_per_k={"q8_0": 36, "q4_0": 19})
    plan = _solve(card)
    assert plan.ok and plan.ctx_per_slot == 32768 and plan.ctx_capped and plan.rung["slots"] == 3


def test_refuses_with_arithmetic_rather_than_4k_slots():
    card = Card(free=24000, weights={"big:q6": 22400, "big:q4": 17500}, kv_per_k={"q8_0": 36, "q4_0": 19})
    plan = _solve(card)
    assert not plan.ok and plan.reason.startswith("REFUSED") and "7000 MiB" in plan.reason
    assert len([l for l in plan.receipt if l.startswith("  [")]) == 24


def test_fixed_ctx_is_a_demand_not_an_override_of_the_reserve():
    card = Card(free=28000, weights={"big:q6": 19500, "big:q4": 15000}, kv_per_k={"q8_0": 36, "q4_0": 19})
    plan = _solve(card, fixed_ctx=65536)
    assert plan.ok and plan.ctx_per_slot == 65536 and plan.rung["kv"] == "q4_0" and plan.rung["slots"] == 1
    assert not _solve(card, fixed_ctx=400000).ok


def test_skip_through_steps_below_a_breached_rung():
    card = Card(free=28000, weights={"big:q6": 19500, "big:q4": 15000}, kv_per_k={"q8_0": 36, "q4_0": 19})
    first = _solve(card)
    nxt = _solve(card, skip_through=first.rung_index)
    assert nxt.ok and nxt.rung_index > first.rung_index


def test_calibrated_overheads_widen_the_margin():
    card = Card(free=40000, weights={"big:q6": 19500, "big:q4": 15000}, kv_per_k={"q8_0": 36, "q4_0": 19})
    cal = {"draft_overhead_mib_by_model": {"big:q6": 3500}, "fit_error_mib_by_model": {"big:q6": 300}}
    plan = _solve(card, cal=cal)
    assert plan.rung["mtp"] and plan.margin_mib == 7000 + 3500 + 300 and plan.draft_overhead_mib == 3500


def test_fit_results_are_cached_across_passes():
    card = Card(free=24000, weights={"big:q6": 22400, "big:q4": 17500}, kv_per_k={"q8_0": 36, "q4_0": 19})
    _solve(card)
    assert len(card.calls) == len({(c[0].model_path, c[0].kv, c[0].slots, c[2]) for c in card.calls})


def test_plan_json_round_trip_carries_extra_args():
    card = Card(free=28000, weights={"big:q6": 19500, "big:q4": 15000}, kv_per_k={"q8_0": 36, "q4_0": 19})
    d = json.loads(_solve(card).to_json())
    assert d["extra_args"].endswith("-ctk q8_0 -ctv q8_0") and d["reserve"]["total_mib"] == 7000


def test_llama_fit_parses_the_last_ctx_and_handles_failure():
    class R:
        def __init__(self, out): self.stdout = out
    rung = vp.Rung("m", "/m.gguf", False, "q8_0", 2)
    seen = {}

    def run(cmd, **kw):
        seen["cmd"] = cmd
        return R("probe -c 4096\nresult: -c 41216 -ngl -1\n")
    assert vp.llama_fit("fit.exe", run=run)(rung, ["-b", "1"], 7000) == 41216
    assert seen["cmd"][:9] == ["fit.exe", "-m", "/m.gguf", "-fa", "on", "-np", "2", "-fitt", "7000"]
    assert vp.llama_fit("fit.exe", run=lambda c, **k: R("nothing"))(rung, [], 1) is None

    def boom(c, **k):
        raise OSError("gone")
    assert vp.llama_fit("fit.exe", run=boom)(rung, [], 1) is None


def test_free_vram_probe():
    class R:
        def __init__(self, rc, out): self.returncode, self.stdout = rc, out
    assert vp.free_vram_mib("smi", run=lambda c, **k: R(0, "28092\n")) == 28092
    assert vp.free_vram_mib("smi", run=lambda c, **k: R(9, "")) is None
    assert vp.free_vram_mib("smi", run=lambda c, **k: R(0, "N/A")) is None


# ---------------------------------------------------------- post-load check
def _plan_dict(mtp: bool, capped: bool = False) -> dict:
    return {"reserve": {"total_mib": 7000}, "rung": {"model": "big:q6", "mtp": mtp, "slots": 1, "kv": "q8_0"},
            "ctx_per_slot": 32768, "ctx_capped": capped, "post_load_tolerance_mib": 256}


def test_post_load_ok_within_tolerance():
    v, cal = vp.judge_post_load(_plan_dict(False), 6800, {}, _policy())
    assert v.ok and not v.calibration_changed and cal == {}


def test_post_load_breach_raises_fit_error_for_non_draft_rung():
    v, cal = vp.judge_post_load(_plan_dict(False), 5500, {}, _policy())
    assert not v.ok and v.deficit_mib == 1500
    assert cal["fit_error_mib_by_model"]["big:q6"] == 1500 + 256
    assert cal["last_measurement"]["free_after_load_mib"] == 5500


def test_post_load_breach_raises_draft_overhead_for_mtp_rung():
    v, cal = vp.judge_post_load(_plan_dict(True), 6000, {"draft_overhead_mib": 3036}, _policy())
    assert not v.ok and cal["draft_overhead_mib_by_model"]["big:q6"] == 3036 + 1000 + 256


def test_uncapped_mtp_overestimate_is_corrected_down_but_capped_is_not():
    _, cal = vp.judge_post_load(_plan_dict(True), 7600, {"draft_overhead_mib": 3036}, _policy())
    assert cal["draft_overhead_mib_by_model"]["big:q6"] == 3036 - 600
    v, cal = vp.judge_post_load(_plan_dict(True, capped=True), 9000, {"draft_overhead_mib": 3036}, _policy())
    assert v.ok and not v.calibration_changed


def test_breach_then_step_down_lands_on_a_safe_rung():
    """Fault injection: the real load takes 1.5 GiB more than fit-params said.
    The verdict corrects the calibration and the re-solve below the breached
    rung keeps the floor."""
    p = _policy()
    card = Card(free=28000, weights={"big:q6": 19500, "big:q4": 15000}, kv_per_k={"q8_0": 36, "q4_0": 19})
    plan = json.loads(_solve(card).to_json())
    actual_free = 7000 - 1500
    v, cal = vp.judge_post_load(plan, actual_free, {}, p)
    assert not v.ok
    card.calls.clear()
    nxt = _solve(card, cal=cal, skip_through=plan["rung_index"])
    assert nxt.ok and nxt.rung_index > plan["rung_index"]
    # every later rung of the breached model is sized with the measured error
    q6 = [m for r, _, m in card.calls if r.model == "big:q6" and not r.mtp]
    assert q6 and all(m == 7000 + 1500 + 256 for m in q6)
    assert nxt.rung["model"] == "big:q4"          # the corrected Q6_K no longer fits at 32K


def test_calibration_file_round_trip(tmp_path: Path):
    path = vp.calibration_path(8000, tmp_path)
    assert vp.load_calibration(path) == {}
    vp.save_calibration(path, {"draft_overhead_mib": 1})
    assert vp.load_calibration(path) == {"draft_overhead_mib": 1}
    path.write_text("{broken")
    assert vp.load_calibration(path) == {}


def test_legacy_calibration_is_honoured():
    p = _policy()
    assert vp.draft_overhead_mib({"draft_overhead_mib": 3036}, "big:q6", p) == 3036
    assert vp.draft_overhead_mib({}, "big:q6", p) == 3000


def test_cli_verify_writes_calibration_and_signals_breach(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("JPRIME_ENGINE_STATE_DIR", str(tmp_path))
    pf = tmp_path / "plan.json"
    pf.write_text(json.dumps(_plan_dict(False)))
    assert vp.main(["verify", "--plan", str(pf), "--free", "5000"]) == 3
    assert json.loads((tmp_path / "vram-calibration-8000.json").read_text())["fit_error_mib_by_model"]["big:q6"] > 0
    assert vp.main(["verify", "--plan", str(pf), "--free", "9000"]) == 0


def test_cli_plan_fails_closed_without_instruments(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("JPRIME_ENGINE_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(vp, "_resolve_models", lambda names: ([], list(names)))
    assert vp.main(["plan", "--preload", "x", "--fit-bin", "nope", "--free", "30000"]) == 2
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert not out["ok"] and "REFUSED" in out["reason"] and "not on disk" in out["receipt"][0]


# ------------------------------------------------------ gpu_lease parity
def _gpu_lease():
    spec = importlib.util.spec_from_file_location("gpu_lease", REPO / "scripts/engine/gpu_lease.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lease_floor_comes_from_the_engine_else_the_same_policy(monkeypatch):
    gl = _gpu_lease()
    sent = {"total_mib": 7168, "profile": vp.PROFILE_SHARED, "lease_on_breach": "terminate"}
    assert gl.resolve_floor({"host_floor": sent}) is sent
    monkeypatch.setenv("JPRIME_HOST_PROFILE", vp.PROFILE_SHARED)
    monkeypatch.setattr(vp, "detect_streaming", lambda policy, names=None: False)
    local = gl.resolve_floor({})
    pol = vp.load_policy()
    assert local["total_mib"] == pol.wddm_floor_mib + pol.host_shared_reserve_mib and local["source"] == "local"


def test_lease_child_env_carries_budget_and_floor():
    env = _gpu_lease().child_env({"A": "1"}, {"total_mib": 7000}, 30000)
    assert env["JPRIME_HOST_FLOOR_MIB"] == "7000" and env["JPRIME_GPU_BUDGET_MIB"] == "23000" and env["A"] == "1"


class _Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def test_lease_watch_fires_once_after_grace():
    gl = _gpu_lease()
    readings = iter([9000, 6000, 6000, 6000, 6000])
    fired: List[str] = []
    clk = _Clock()
    w = gl.HostFloorWatch(probe=lambda: next(readings), floor_mib=7000, grace_s=4, poll_s=1,
                          on_breach=fired.append, blind_is_breach=True, clock=clk)
    for _ in range(5):
        w.tick()
        clk.t += 2
    assert len(fired) == 1 and "6000 MiB" in fired[0] and w.min_free_mib == 6000


def test_lease_watch_recovers_before_grace_and_blind_policy():
    gl = _gpu_lease()
    fired: List[str] = []
    clk = _Clock()
    seq = iter([6000, 8000, 6000, 8000])
    w = gl.HostFloorWatch(probe=lambda: next(seq), floor_mib=7000, grace_s=3, poll_s=1,
                          on_breach=fired.append, blind_is_breach=True, clock=clk)
    for _ in range(4):
        w.tick()
        clk.t += 2
    assert fired == []
    blind_shared = gl.HostFloorWatch(probe=lambda: None, floor_mib=7000, grace_s=0, poll_s=1,
                                     on_breach=fired.append, blind_is_breach=True, clock=clk)
    blind_shared.tick()
    assert fired and "unreadable" in fired[0]
    fired.clear()
    blind_dedicated = gl.HostFloorWatch(probe=lambda: None, floor_mib=7000, grace_s=0, poll_s=1,
                                        on_breach=fired.append, blind_is_breach=False, clock=clk)
    blind_dedicated.tick()
    assert fired == []


def test_lease_terminates_a_job_that_breaches_the_floor(monkeypatch):
    """End to end through main(): a fake J-Prime grants the lease with a
    floor, the card then reads below it, and the job is terminated with
    exit 76 and the lease released."""
    gl = _gpu_lease()
    posts: List[str] = []

    class FakeClient:
        def __init__(self, base, timeout): pass

        def post(self, path, body, timeout=None):
            posts.append(path)
            if path.endswith("acquire"):
                return {"token": "t", "gpu_free_mib": 30000,
                        "host_floor": {"total_mib": 7000, "profile": vp.PROFILE_SHARED,
                                       "lease_watch_poll_s": 0.05, "lease_breach_grace_s": 0.1,
                                       "lease_on_breach": "terminate"}}
            return {"state": "serving", "reloaded": []}

    monkeypatch.setattr(gl, "Client", FakeClient)
    monkeypatch.setattr(vp, "find_nvidia_smi", lambda: "smi")
    monkeypatch.setattr(vp, "free_vram_mib", lambda smi=None, run=None: 5000)
    rc = gl.main(["--", sys.executable, "-c", "import time; time.sleep(30)"])
    assert rc == gl.EX_HOST_FLOOR and posts[-1] == "/v1/lease/release"


def test_lease_refuses_unwatchable_shared_host(monkeypatch):
    gl = _gpu_lease()

    class FakeClient:
        def __init__(self, base, timeout): pass

        def post(self, path, body, timeout=None):
            if path.endswith("acquire"):
                return {"token": "t", "gpu_free_mib": 30000,
                        "host_floor": {"total_mib": 7000, "profile": vp.PROFILE_SHARED}}
            return {}

    monkeypatch.setattr(gl, "Client", FakeClient)
    monkeypatch.setattr(vp, "find_nvidia_smi", lambda: None)
    assert gl.main(["--", sys.executable, "-c", "pass"]) == gl.EX_TEMPFAIL


# ------------------------------------------------- launcher stale-shell immunity
@pytest.mark.skipif(os.name != "nt" or not shutil.which("powershell"), reason="Windows PowerShell launcher")
def test_launcher_replaces_stale_shell_settings_with_persisted_ones():
    """Sync-PersistedEnv, extracted from the launcher's own AST: a JPRIME_*
    value only the calling shell has is dropped, and a persisted one wins
    over the shell's stale copy."""
    script = REPO / "scripts/engine/jprime_engine.ps1"
    ps = f"""
$ast = [System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$null, [ref]$null)
$fn = $ast.FindAll({{ $args[0] -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $args[0].Name -eq 'Sync-PersistedEnv' }}, $true) | Select-Object -First 1
. ([scriptblock]::Create($fn.Extent.Text))
$AllowProcessEnv = $false
$env:JPRIME_ZZ_STALE_ONLY_IN_SHELL = 'stale'
$env:JPRIME_ENGINE_PRELOAD = 'stale-model-from-old-shell'
$src = Sync-PersistedEnv
@{{ src = $src; stale = [string]$env:JPRIME_ZZ_STALE_ONLY_IN_SHELL; preload = [string]$env:JPRIME_ENGINE_PRELOAD;
   persisted = [string][Environment]::GetEnvironmentVariable('JPRIME_ENGINE_PRELOAD', 'User') }} | ConvertTo-Json -Compress
"""
    out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                         capture_output=True, text=True, timeout=60)
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["stale"] == ""
    assert got["preload"] == got["persisted"] and got["preload"] != "stale-model-from-old-shell"
    assert got["src"].startswith("persisted environment")


def test_cli_plan_success_path_and_reserve(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("JPRIME_ENGINE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("JPRIME_HOST_PROFILE", vp.PROFILE_SHARED)
    monkeypatch.setenv("JPRIME_ENGINE_EXTRA_ARGS", " ".join(BASE))
    monkeypatch.setattr(vp, "detect_streaming", lambda policy, names=None: True)
    monkeypatch.setattr(vp, "_resolve_models", lambda names: ([("big:q6", "/m/q6.gguf")], ["big:q4"]))
    pol = vp.load_policy()
    reserve = pol.wddm_floor_mib + pol.host_shared_reserve_mib + pol.stream_display_reserve_mib
    card = Card(free=reserve + 21000, weights={"big:q6": 19500}, kv_per_k={"q8_0": 36, "q4_0": 19})
    monkeypatch.setattr(vp, "llama_fit", lambda fit_bin, flash_attn="on", run=None: card)
    fit_bin = tmp_path / "llama-fit-params.exe"
    fit_bin.write_text("")
    assert vp.main(["plan", "--preload", "big:q6", "--fit-bin", str(fit_bin), "--free", str(card.free)]) == 0
    plan = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert plan["ok"] and plan["rung"]["slots"] == 1 and not plan["rung"]["mtp"]
    assert plan["receipt"][0].startswith("ladder models not on disk")
    assert vp.main(["reserve"]) == 0
    r = json.loads(capsys.readouterr().out.strip())
    assert r["total_mib"] == reserve and r["lease_on_breach"] in ("terminate", "warn")
