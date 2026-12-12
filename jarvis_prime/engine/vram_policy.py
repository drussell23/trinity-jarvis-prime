"""Host-safe VRAM policy: how much of the card J-Prime (and anything holding
its lease) may take, and the launch plan that respects it.

Why this exists (incident 2026-12-04, JARVIS ``reports/jprime-vram-display-
contention-2026-12-04.md``): on a Hyper-V GPU-PV guest the RTX 5090 is shared
with the PHYSICAL host's desktop. When J-Prime left 2.2 GiB free, the host's
own monitor (Chrome, DWM) flickered green -- not only the Moonlight stream.
So the reserve has three parts, and the first two never depend on whether
anyone is streaming:

    total_reserve = wddm_floor                       (always)
                  + host_shared_reserve  (GPU-PV guest: another OS draws on this card)
                  + stream_display_reserve (a Sunshine-class streamer is running)

``nvidia-smi`` inside the guest reports the whole card, host usage included,
so ``free`` is measured live at every decision; the reserve is headroom for
the host to GROW into, on top of what it already uses.

The launch plan (:func:`solve`) holds two invariants, never trading one for
the other: free-after-load >= total_reserve, and ctx-per-slot >= the policy
minimum. It sheds in the policy's declared order (default: slots, then KV
quantisation, then MTP drafting, then a leaner registered quant) and refuses
with the arithmetic when nothing fits -- it never boots a 4K-per-slot server
and never starves the host.

Standard library only: ``scripts/engine/gpu_lease.py`` imports it from any
venv, on Windows or under WSL.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PROFILE_AUTO = "auto"
PROFILE_SHARED = "gpupv_shared_host"
PROFILE_DEDICATED = "dedicated"
SHED_AXES = ("slots", "kv", "mtp", "model")

POLICY_ENV = "JPRIME_VRAM_POLICY"
_REPO = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = _REPO / "config" / "jprime_vram_policy.json"

#: policy field -> env var that overrides it (env wins over the file).
ENV_OVERRIDES: Dict[str, str] = {
    "host_profile": "JPRIME_HOST_PROFILE",
    "wddm_floor_mib": "JPRIME_WDDM_FLOOR_MIB",
    "host_shared_reserve_mib": "JPRIME_HOST_SHARED_RESERVE_MIB",
    "stream_display_reserve_mib": "JPRIME_STREAM_RESERVE_MIB",
    "min_ctx_per_slot": "JPRIME_MIN_CTX_PER_SLOT",
    "target_ctx_per_slot": "JPRIME_TARGET_CTX_PER_SLOT",
    "max_slots": "JPRIME_MAX_SLOTS",
    "kv_ladder": "JPRIME_KV_LADDER",
    "shed_order": "JPRIME_SHED_ORDER",
    "model_ladder": "JPRIME_MODEL_LADDER",
    "lease_on_breach": "JPRIME_LEASE_ON_BREACH",
}


@dataclass(frozen=True)
class Policy:
    host_profile: str = PROFILE_AUTO
    wddm_floor_mib: int = 1024
    host_shared_reserve_mib: int = 5120
    stream_display_reserve_mib: int = 1024
    stream_processes: Tuple[str, ...] = ("sunshine", "sunshinesvc")
    min_ctx_per_slot: int = 16384
    target_ctx_per_slot: int = 32768
    max_slots: int = 3
    kv_ladder: Tuple[str, ...] = ("q8_0", "q4_0")
    shed_order: Tuple[str, ...] = SHED_AXES
    model_ladder: Tuple[str, ...] = ()
    default_draft_overhead_mib: int = 1600
    post_load_tolerance_mib: int = 256
    max_post_load_retries: int = 2
    lease_watch_poll_s: float = 2.0
    lease_breach_grace_s: float = 6.0
    lease_on_breach: str = "terminate"

    def __post_init__(self) -> None:
        order = tuple(self.shed_order)
        if sorted(order) != sorted(SHED_AXES):
            raise ValueError(f"shed_order must be a permutation of {SHED_AXES}, got {order}")
        if self.min_ctx_per_slot > self.target_ctx_per_slot:
            raise ValueError("min_ctx_per_slot exceeds target_ctx_per_slot")
        if self.host_profile not in (PROFILE_AUTO, PROFILE_SHARED, PROFILE_DEDICATED):
            raise ValueError(f"unknown host_profile {self.host_profile!r}")
        if self.lease_on_breach not in ("terminate", "warn"):
            raise ValueError(f"lease_on_breach must be terminate|warn, got {self.lease_on_breach!r}")
        if not self.kv_ladder or self.max_slots < 1:
            raise ValueError("kv_ladder must be non-empty and max_slots >= 1")


def _coerce(name: str, raw: Any) -> Any:
    kind = {f.name: f.type for f in fields(Policy)}[name]
    if "Tuple" in str(kind):
        if isinstance(raw, str):
            raw = [p for p in (s.strip() for s in raw.split(",")) if p]
        return tuple(str(x) for x in raw)
    if kind in (int, "int"):
        return int(raw)
    if kind in (float, "float"):
        return float(raw)
    return str(raw).strip()


def load_policy(path: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> Policy:
    """The file (``JPRIME_VRAM_POLICY`` or ``config/jprime_vram_policy.json``),
    then env overrides. A missing file means the built-in defaults; a broken
    one is an error -- a typo must not silently become 'no reserve'."""
    env = os.environ if env is None else env
    p = Path(path or env.get(POLICY_ENV) or DEFAULT_POLICY_PATH)
    raw: Dict[str, Any] = {}
    if p.is_file():
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    known = {f.name for f in fields(Policy)}
    values = {k: _coerce(k, v) for k, v in raw.items() if k in known}
    for key, var in ENV_OVERRIDES.items():
        v = (env.get(var) or "").strip()
        if v:
            values[key] = _coerce(key, v)
    return Policy(**values)


# ------------------------------------------------------------------ the host
def _windows_dirs() -> List[str]:
    out = []
    if os.environ.get("WINDIR"):
        out.append(os.environ["WINDIR"])
    out.append("/mnt/c/Windows")       # this same guest, seen from WSL2
    return out


def detect_host_profile(windows_dirs: Optional[Sequence[str]] = None) -> str:
    """A GPU-PV guest is recognisable by the host's NVIDIA driver being
    projected into ``HostDriverStore`` instead of installed. Seen from WSL2
    in such a guest, the same folder is under /mnt/c."""
    for w in (windows_dirs if windows_dirs is not None else _windows_dirs()):
        if glob.glob(os.path.join(w, "System32", "HostDriverStore", "FileRepository", "nv_dispi.inf_amd64_*")):
            return PROFILE_SHARED
    return PROFILE_DEDICATED


def running_process_names(run: Callable[..., Any] = subprocess.run) -> Optional[List[str]]:
    """Lower-cased image names without extension; ``None`` = cannot tell."""
    try:
        import psutil  # type: ignore
        return [re.sub(r"\.exe$", "", (p.info.get("name") or "").lower())
                for p in psutil.process_iter(["name"])]
    except ImportError:
        pass
    tasklist = shutil.which("tasklist") or shutil.which("tasklist.exe")
    if tasklist:
        try:
            r = run([tasklist, "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=10, check=False)
            return [re.sub(r"\.exe$", "", line.split(",")[0].strip('"').lower())
                    for line in r.stdout.splitlines() if line.strip()]
        except (OSError, subprocess.SubprocessError):
            return None
    proc = Path("/proc")
    if proc.is_dir():
        names = []
        for comm in proc.glob("[0-9]*/comm"):
            try:
                names.append(comm.read_text().strip().lower())
            except OSError:
                continue
        return names
    return None


def detect_streaming(policy: Policy, names: Optional[Sequence[str]] = None) -> bool:
    """A streamer running counts as streaming: Sunshine allocates its capture
    and encoder surfaces when a client connects, and the engine cannot see a
    connect coming. Unknown process list -> assume streaming (fail safe)."""
    names = running_process_names() if names is None else names
    if names is None:
        return True
    wanted = {s.lower() for s in policy.stream_processes}
    return any(n in wanted for n in names)


@dataclass(frozen=True)
class Reserve:
    profile: str
    streaming: bool
    wddm_floor_mib: int
    host_shared_mib: int
    stream_mib: int

    @property
    def total_mib(self) -> int:
        return self.wddm_floor_mib + self.host_shared_mib + self.stream_mib

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["total_mib"] = self.total_mib
        return d

    def describe(self) -> str:
        return (f"reserve {self.total_mib} MiB = wddm {self.wddm_floor_mib} + host_shared {self.host_shared_mib}"
                f" ({self.profile}) + stream {self.stream_mib} ({'streamer running' if self.streaming else 'no streamer'})")


def resolve_reserve(policy: Policy, *, profile: Optional[str] = None,
                    streaming: Optional[bool] = None) -> Reserve:
    prof = profile or (policy.host_profile if policy.host_profile != PROFILE_AUTO else detect_host_profile())
    strm = detect_streaming(policy) if streaming is None else streaming
    return Reserve(profile=prof, streaming=strm, wddm_floor_mib=policy.wddm_floor_mib,
                   host_shared_mib=policy.host_shared_reserve_mib if prof == PROFILE_SHARED else 0,
                   stream_mib=policy.stream_display_reserve_mib if strm else 0)


def engine_headroom_mib() -> int:
    """The engine's runtime admission headroom: the live total reserve, unless
    the operator pinned ``JPRIME_ENGINE_VRAM_HEADROOM_MIB``."""
    raw = (os.environ.get("JPRIME_ENGINE_VRAM_HEADROOM_MIB") or "").strip()
    if raw:
        return int(raw)
    return resolve_reserve(load_policy()).total_mib


# ------------------------------------------------------------- calibration
def calibration_path(port: int, state_dir: Optional[Path] = None) -> Path:
    if state_dir is None:
        raw = (os.environ.get("JPRIME_ENGINE_STATE_DIR") or "").strip()
        state_dir = Path(raw) if raw else Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local/share") / "JARVIS" / "jprime" / "state"
    return Path(state_dir) / f"vram-calibration-{port}.json"


def load_calibration(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def save_calibration(path: Path, cal: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def draft_overhead_mib(cal: Dict[str, Any], model: str, policy: Policy) -> int:
    """MTP/draft memory llama-fit-params cannot see: measured per model, then
    the legacy global measurement, then the policy default."""
    per = cal.get("draft_overhead_mib_by_model") or {}
    if model in per:
        return int(per[model])
    if cal.get("draft_overhead_mib") is not None:
        return int(cal["draft_overhead_mib"])
    return policy.default_draft_overhead_mib


def fit_error_mib(cal: Dict[str, Any], model: str) -> int:
    """Measured under-prediction of llama-fit-params itself (non-draft)."""
    return int((cal.get("fit_error_mib_by_model") or {}).get(model, 0))


# ------------------------------------------------------------ llama args
_SPEC_PREFIXES = ("--spec", "--draft")
_DRAFT_FLAGS = ("-md", "--model-draft")
_KV_FLAGS = ("-ctk", "-ctv", "--cache-type-k", "--cache-type-v")
_PLAN_OWNED = ("-np", "--parallel", "-c", "--ctx-size")
#: Server-only flags llama-fit-params rejects; host-RAM caches are not device memory.
_FIT_DROP_FLAG = ("-kvu", "--kv-unified")
_FIT_DROP_VALUE = ("-cram", "--cache-ram", "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints", "--cache-reuse")


def split_args(raw: str) -> List[str]:
    return shlex.split(raw or "", posix=os.name != "nt")


def _is_spec(tok: str) -> bool:
    return tok.startswith(_SPEC_PREFIXES) or tok in _DRAFT_FLAGS


def _takes_value(tokens: Sequence[str], i: int) -> bool:
    return i + 1 < len(tokens) and not tokens[i + 1].startswith("-")


def uses_draft(tokens: Sequence[str]) -> bool:
    for i, t in enumerate(tokens):
        if t in _DRAFT_FLAGS:
            return True
        if t == "--spec-type" and i + 1 < len(tokens) and tokens[i + 1] != "none":
            return True
    return False


def rung_args(base: Sequence[str], *, kv: str, mtp: bool) -> List[str]:
    """The operator's llama-server flags with the plan's axes applied: KV
    types replaced by the rung's matched pair, slot/ctx flags removed (the
    plan owns them), and speculative flags dropped when the rung sheds MTP."""
    out: List[str] = []
    i = 0
    while i < len(base):
        t = base[i]
        if t in _KV_FLAGS or t in _PLAN_OWNED:
            i += 2
            continue
        if _is_spec(t) and not mtp:
            i += 2 if _takes_value(base, i) else 1
            continue
        out.append(t)
        i += 1
    return out + ["-ctk", kv, "-ctv", kv]


def fit_args(server_args: Sequence[str]) -> List[str]:
    """What llama-fit-params accepts out of a llama-server command line."""
    out: List[str] = []
    i = 0
    while i < len(server_args):
        t = server_args[i]
        if t in _FIT_DROP_FLAG:
            i += 1
            continue
        if t in _FIT_DROP_VALUE:
            i += 2
            continue
        if _is_spec(t):
            i += 2 if _takes_value(server_args, i) else 1
            continue
        out.append(t)
        i += 1
    return out


# ----------------------------------------------------------------- ladder
@dataclass(frozen=True)
class Rung:
    model: str
    model_path: str
    mtp: bool
    kv: str
    slots: int

    def label(self) -> str:
        return f"{self.model} slots={self.slots} kv={self.kv}/{self.kv} mtp={'on' if self.mtp else 'off'}"


def build_ladder(models: Sequence[Tuple[str, str]], *, max_slots: int, kv_ladder: Sequence[str],
                 mtp_available: bool, shed_order: Sequence[str]) -> List[Rung]:
    """Best-first rungs. ``shed_order[0]`` varies fastest: with the default
    order every slot count is tried before the KV type steps down, every KV
    type before MTP goes, and all of that before a leaner quant."""
    axes = {
        "slots": list(range(max_slots, 0, -1)),
        "kv": list(kv_ladder),
        "mtp": [True, False] if mtp_available else [False],
        "model": list(models),
    }
    outer_first = list(reversed(list(shed_order)))
    rungs = []
    for combo in itertools.product(*(axes[a] for a in outer_first)):
        v = dict(zip(outer_first, combo))
        name, path = v["model"]
        rungs.append(Rung(model=name, model_path=path, mtp=v["mtp"], kv=v["kv"], slots=v["slots"]))
    return rungs


# ------------------------------------------------------------------ solve
@dataclass
class Plan:
    ok: bool
    reserve: Dict[str, Any]
    free_now_mib: Optional[int]
    receipt: List[str] = field(default_factory=list)
    rung: Optional[Dict[str, Any]] = None
    rung_index: int = -1
    ctx_per_slot: int = 0
    ctx_capped: bool = False
    margin_mib: int = 0
    draft_overhead_mib: int = 0
    server_args: List[str] = field(default_factory=list)
    reason: str = ""
    max_post_load_retries: int = 0
    post_load_tolerance_mib: int = 0

    def to_json(self) -> str:
        d = asdict(self)
        d["extra_args"] = " ".join(self.server_args)
        return json.dumps(d)


FitFn = Callable[[Rung, List[str], int], Optional[int]]


def solve(ladder: Sequence[Rung], *, policy: Policy, reserve: Reserve, free_now_mib: Optional[int],
          base_args: Sequence[str], cal: Dict[str, Any], fit: FitFn,
          skip_through: int = -1, fixed_ctx: int = 0) -> Plan:
    """First rung (after ``skip_through``) whose fit reaches the TARGET context
    per slot; failing that, the first that reaches the MINIMUM; failing that,
    a refusal carrying every rung's arithmetic. ``fixed_ctx`` (an operator's
    explicit -Ctx) makes target and minimum that one value."""
    target = fixed_ctx or policy.target_ctx_per_slot
    minimum = fixed_ctx or policy.min_ctx_per_slot
    plan = Plan(ok=False, reserve=reserve.as_dict(), free_now_mib=free_now_mib,
                max_post_load_retries=policy.max_post_load_retries,
                post_load_tolerance_mib=policy.post_load_tolerance_mib)
    plan.receipt.append(reserve.describe())
    plan.receipt.append(f"free now {free_now_mib if free_now_mib is not None else '?'} MiB; "
                        f"ctx/slot target {target}, minimum {minimum}")
    cache: Dict[Tuple[Any, ...], Optional[int]] = {}
    evaluated: List[Tuple[int, Rung, int, int, int, List[str]]] = []
    for idx, rung in enumerate(ladder):
        if idx <= skip_through:
            continue
        overhead = draft_overhead_mib(cal, rung.model, policy) if rung.mtp else 0
        margin = reserve.total_mib + overhead + fit_error_mib(cal, rung.model)
        args = rung_args(base_args, kv=rung.kv, mtp=rung.mtp)
        key = (rung.model_path, rung.kv, rung.slots, margin)
        if key not in cache:
            cache[key] = fit(rung, fit_args(args), margin)
        total = cache[key] or 0
        per_slot = (total // rung.slots) // 256 * 256
        plan.receipt.append(f"  [{idx}] {rung.label()}: margin {margin} MiB -> "
                            f"{'no fit' if not total else f'{total} total, {per_slot}/slot'}")
        evaluated.append((idx, rung, per_slot, margin, overhead, args))
    for floor in (target, minimum):
        for idx, rung, per_slot, margin, overhead, args in evaluated:
            if per_slot >= floor:
                ctx = min(per_slot, target)
                plan.ok, plan.rung, plan.rung_index = True, asdict(rung), idx
                plan.ctx_per_slot, plan.ctx_capped = ctx, ctx < per_slot
                plan.margin_mib, plan.draft_overhead_mib = margin, overhead
                plan.server_args = args
                plan.reason = (f"chose [{idx}] {rung.label()} ctx/slot={ctx}"
                               f" ({'meets target' if floor == target else 'below target, above minimum'})")
                plan.receipt.append(plan.reason)
                return plan
    best = max((e[2] for e in evaluated), default=0)
    plan.reason = (f"REFUSED: no rung keeps {reserve.total_mib} MiB free with >= {minimum} ctx/slot "
                   f"(best {best}/slot). Register a leaner quant in the model ladder, free host VRAM, "
                   f"or lower the policy reserve deliberately.")
    plan.receipt.append(plan.reason)
    return plan


# --------------------------------------------------------- post-load check
@dataclass
class Verdict:
    ok: bool
    free_after_mib: int
    reserve_mib: int
    deficit_mib: int
    calibration_changed: bool
    note: str


def judge_post_load(plan: Dict[str, Any], free_after_mib: int, cal: Dict[str, Any],
                    policy: Policy) -> Tuple[Verdict, Dict[str, Any]]:
    """Compare what the load actually left free with the reserve. A breach
    raises the term that was under-estimated (MTP overhead for a drafting
    rung, the fit error otherwise) by the measured deficit, so the next solve
    is honest. When the fit was not capped, the drafting overhead is also
    corrected downward (the old two-sided calibration). Returns the verdict
    and the updated calibration."""
    reserve = int(plan["reserve"]["total_mib"])
    tol = int(plan.get("post_load_tolerance_mib", policy.post_load_tolerance_mib))
    rung = plan["rung"]
    model = rung["model"]
    deficit = reserve - free_after_mib
    new = json.loads(json.dumps(cal))
    changed = False
    if rung["mtp"]:
        old = draft_overhead_mib(cal, model, policy)
        corr = old
        if deficit > tol:
            corr = old + deficit + tol
        elif not plan.get("ctx_capped") and abs(deficit) > 128:
            corr = max(0, old + deficit)
        if corr != old:
            new.setdefault("draft_overhead_mib_by_model", {})[model] = corr
            changed = True
    elif deficit > tol:
        new.setdefault("fit_error_mib_by_model", {})[model] = fit_error_mib(cal, model) + deficit + tol
        changed = True
    ok = free_after_mib >= reserve - tol
    if changed or not ok:
        new["last_measurement"] = {"rung": rung, "ctx_per_slot": plan.get("ctx_per_slot"),
                                   "reserve_mib": reserve, "free_after_load_mib": free_after_mib,
                                   "deficit_mib": max(0, deficit)}
    note = (f"free after load {free_after_mib} MiB vs reserve {reserve} MiB: "
            + ("ok" if ok else f"BREACH by {deficit} MiB"))
    return Verdict(ok, free_after_mib, reserve, max(0, deficit), changed, note), new


# --------------------------------------------------------------- probes
def find_nvidia_smi() -> Optional[str]:
    exe = shutil.which("nvidia-smi")
    if exe:
        return exe
    for w in _windows_dirs():
        hits = sorted(glob.glob(os.path.join(w, "System32", "HostDriverStore", "FileRepository",
                                             "nv_dispi.inf_amd64_*", "nvidia-smi.exe")),
                      key=os.path.getmtime, reverse=True)
        if hits:
            return hits[0]
    return None


def free_vram_mib(smi: Optional[str] = None, run: Callable[..., Any] = subprocess.run) -> Optional[int]:
    smi = smi or find_nvidia_smi()
    if not smi:
        return None
    try:
        r = run([smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        return int(float(r.stdout.strip().splitlines()[0]))
    except ValueError:
        return None


def llama_fit(fit_bin: str, flash_attn: str = "on",
              run: Callable[..., Any] = subprocess.run) -> FitFn:
    """llama.cpp's own allocator: the largest total -c that leaves ``margin``
    MiB free on the card as it is right now."""
    def fit(rung: Rung, args: List[str], margin: int) -> Optional[int]:
        cmd = [fit_bin, "-m", rung.model_path, "-fa", flash_attn, "-np", str(rung.slots),
               "-fitt", str(margin), *args]
        try:
            r = run(cmd, capture_output=True, text=True, timeout=300, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        hits = re.findall(r"(?:^|\s)-c\s+(\d+)", r.stdout or "")
        return int(hits[-1]) if hits else None
    return fit


# ------------------------------------------------------------------- CLI
def _resolve_models(names: Sequence[str]) -> Tuple[List[Tuple[str, str]], List[str]]:
    from .model_store import ModelStore
    store = ModelStore()
    found, missing = [], []
    for n in names:
        spec = store.resolve(n)
        if spec and Path(spec.model_path).is_file():
            found.append((spec.name, str(spec.model_path)))
        else:
            missing.append(n)
    return found, missing


def _dedupe(xs: Sequence[str]) -> List[str]:
    seen, out = set(), []
    for x in xs:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _cmd_plan(a: argparse.Namespace, policy: Policy) -> int:
    names = _dedupe([a.preload, *policy.model_ladder])
    models, missing = _resolve_models(names)
    base = split_args(os.environ.get("JPRIME_ENGINE_EXTRA_ARGS", ""))
    slots = a.max_slots or policy.max_slots
    reserve = resolve_reserve(policy)
    cal = load_calibration(calibration_path(a.port))
    smi = find_nvidia_smi()
    free = a.free if a.free is not None else free_vram_mib(smi)
    if not models or not a.fit_bin or not Path(a.fit_bin).is_file() or free is None:
        why = ("no ladder model is registered on disk" if not models else
               "llama-fit-params not found" if not a.fit_bin or not Path(a.fit_bin).is_file() else
               "nvidia-smi unreadable")
        plan = Plan(ok=False, reserve=reserve.as_dict(), free_now_mib=free,
                    reason=f"REFUSED: cannot plan safely: {why}")
        plan.receipt = [reserve.describe(), plan.reason]
    else:
        ladder = build_ladder(models, max_slots=slots, kv_ladder=policy.kv_ladder,
                              mtp_available=uses_draft(base), shed_order=policy.shed_order)
        plan = solve(ladder, policy=policy, reserve=reserve, free_now_mib=free, base_args=base,
                     cal=cal, fit=llama_fit(a.fit_bin, os.environ.get("JPRIME_ENGINE_FLASH_ATTN") or "on"),
                     skip_through=a.skip_through, fixed_ctx=a.fixed_ctx)
    if missing:
        plan.receipt.insert(0, f"ladder models not on disk (skipped): {', '.join(missing)}")
    print(plan.to_json())
    return 0 if plan.ok else 2


def _cmd_verify(a: argparse.Namespace, policy: Policy) -> int:
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8-sig"))
    path = calibration_path(a.port)
    verdict, new = judge_post_load(plan, a.free, load_calibration(path), policy)
    if verdict.calibration_changed or not verdict.ok:
        new["measured_at"] = __import__("datetime").datetime.now().isoformat(timespec="seconds")
        save_calibration(path, new)
    print(json.dumps(asdict(verdict)))
    return 0 if verdict.ok else 3


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m jarvis_prime.engine.vram_policy", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="solve a launch plan (JSON on stdout; rc 2 = refused)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--preload", required=True)
    p.add_argument("--max-slots", type=int, default=0)
    p.add_argument("--fit-bin", default="")
    p.add_argument("--free", type=int, default=None, help="override the live free-VRAM reading")
    p.add_argument("--skip-through", type=int, default=-1)
    p.add_argument("--fixed-ctx", type=int, default=0)
    v = sub.add_parser("verify", help="judge a loaded plan against the reserve (rc 3 = breach)")
    v.add_argument("--port", type=int, default=8000)
    v.add_argument("--plan", required=True)
    v.add_argument("--free", type=int, required=True)
    sub.add_parser("reserve", help="the live reserve as JSON")
    a = ap.parse_args(argv)
    policy = load_policy()
    if a.cmd == "plan":
        return _cmd_plan(a, policy)
    if a.cmd == "verify":
        return _cmd_verify(a, policy)
    r = resolve_reserve(policy)
    out = r.as_dict()
    out.update(lease_watch_poll_s=policy.lease_watch_poll_s, lease_breach_grace_s=policy.lease_breach_grace_s,
               lease_on_breach=policy.lease_on_breach)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
