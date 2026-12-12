#!/usr/bin/env python3
"""Run a GPU job under J-Prime's training lease -- the card's one arbitration lock.

    python gpu_lease.py --holder reactor --purpose "grpo lora" -- python -m reactor_core.train ...

J-Prime owns the GPU. Its lease (``/v1/lease``, jarvis_prime/engine/lease.py)
drains in-flight generations, stops every engine, and returns only once
``nvidia-smi`` shows the memory actually freed. This wrapper is a thin client
for it, for jobs that are not driven by JARVIS's own training handoff:

  1. acquire the lease (blocks while J-Prime drains and verifies release);
  2. renew it every ttl/3 in the background while the command runs;
  3. release it -- always, including on Ctrl+C / SIGTERM / a crashed child --
     which makes J-Prime restore the models it unloaded.

If this process is SIGKILLed the renewals stop and the lease EXPIRES after
--ttl seconds; J-Prime then restores, still subject to its measured VRAM
admission, so an orphaned trainer still on the card cannot cause an OOM.

Standard library only, so it runs from any venv on Windows or inside WSL2.
The control token comes from JPRIME_CONTROL_TOKEN, JPRIME_CONTROL_TOKEN_FILE,
or the file J-Prime advertises at /v1/control (a Windows path is translated
to its /mnt/<drive> form when this runs under WSL).

HOST FLOOR. The lease lends the card minus a host-safe floor, not the whole
card: on a Hyper-V GPU-PV guest the physical host's desktop draws on the same
GPU, and starving it turns the host's own monitor green (incident
2026-12-04). J-Prime returns the floor with the lease (``host_floor``, from
jarvis_prime/engine/vram_policy.py -- the same policy that sizes J-Prime
itself). This wrapper:

  * exports it to the command: JPRIME_GPU_BUDGET_MIB (free at grant minus the
    floor) and JPRIME_HOST_FLOOR_MIB, for jobs that cap their own allocator;
  * WATCHES the card while the command runs; free VRAM below the floor for
    longer than the grace period terminates the command (policy
    ``lease_on_breach``: terminate | warn). A killed training step is
    recoverable; a corrupted host display is the incident.

On a shared host with no way to read free VRAM, it refuses to run rather than
run unwatched (``--no-host-floor`` overrides, deliberately).

Exit code: the command's own; 75 (EX_TEMPFAIL) if the lease could not be
acquired or the floor cannot be enforced; 76 if the command was terminated
for breaching the floor.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional

# The policy module is stdlib-only and lives in this repo; import it from the
# checkout so the floor is computed by the same code that sizes J-Prime.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jarvis_prime.engine import vram_policy  # noqa: E402

EX_TEMPFAIL = 75
EX_HOST_FLOOR = 76


def _win_to_wsl(raw: str) -> str:
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
    if os.name != "nt" and m:
        return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    return raw


def control_token(base: str) -> str:
    tok = (os.environ.get("JPRIME_CONTROL_TOKEN") or "").strip()
    if tok:
        return tok
    path = (os.environ.get("JPRIME_CONTROL_TOKEN_FILE") or "").strip()
    if not path:
        with urllib.request.urlopen(base + "/v1/control", timeout=10) as r:
            desc = json.loads(r.read().decode() or "{}")
        if not desc.get("available") or desc.get("source") != "file" or not desc.get("token_file"):
            raise SystemExit(f"gpu_lease: J-Prime gives no token file ({desc!r}); set JPRIME_CONTROL_TOKEN")
        path = _win_to_wsl(str(desc["token_file"]))
        if Path(path).name != "control_token":
            raise SystemExit(f"gpu_lease: refusing advertised token path {path!r}")
    return Path(path).expanduser().read_text(encoding="utf-8").strip()


class Client:
    def __init__(self, base: str, timeout: float) -> None:
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.token = control_token(self.base)

    def post(self, path: str, body: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + self.token})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            raw = r.read().decode()
        return json.loads(raw) if raw.strip() else {}


def resolve_floor(granted: Dict[str, Any]) -> Dict[str, Any]:
    """The floor J-Prime sent with the lease; an engine too old to send one
    gets the floor computed locally from the same policy."""
    floor = granted.get("host_floor")
    if isinstance(floor, dict) and floor.get("total_mib") is not None:
        return floor
    policy = vram_policy.load_policy()
    out = vram_policy.resolve_reserve(policy).as_dict()
    out.update(lease_watch_poll_s=policy.lease_watch_poll_s, lease_breach_grace_s=policy.lease_breach_grace_s,
               lease_on_breach=policy.lease_on_breach, source="local")
    return out


def child_env(base: Dict[str, str], floor: Dict[str, Any], gpu_free_mib: Optional[int]) -> Dict[str, str]:
    env = dict(base)
    total = int(floor["total_mib"])
    env["JPRIME_HOST_FLOOR_MIB"] = str(total)
    if gpu_free_mib is not None:
        env["JPRIME_GPU_BUDGET_MIB"] = str(max(0, int(gpu_free_mib) - total))
    return env


class HostFloorWatch:
    """Polls free VRAM; a breach of ``floor_mib`` that lasts ``grace_s``
    fires ``on_breach`` once. A probe that cannot read counts as a breach
    tick only on a shared host -- the instrument going dark is not 'fine'."""

    def __init__(self, *, probe: Callable[[], Optional[int]], floor_mib: int, grace_s: float, poll_s: float,
                 on_breach: Callable[[str], None], blind_is_breach: bool,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.probe, self.floor_mib, self.grace_s, self.poll_s = probe, floor_mib, grace_s, poll_s
        self.on_breach, self.blind_is_breach, self.clock = on_breach, blind_is_breach, clock
        self.breach_since: Optional[float] = None
        self.fired = False
        self.min_free_mib: Optional[int] = None
        self._stop = threading.Event()

    def tick(self) -> None:
        free = self.probe()
        if free is not None:
            self.min_free_mib = free if self.min_free_mib is None else min(self.min_free_mib, free)
        bad = (free is None and self.blind_is_breach) or (free is not None and free < self.floor_mib)
        if not bad:
            self.breach_since = None
            return
        now = self.clock()
        if self.breach_since is None:
            self.breach_since = now
        if not self.fired and now - self.breach_since >= self.grace_s:
            self.fired = True
            seen = "unreadable" if free is None else f"{free} MiB"
            self.on_breach(f"free VRAM {seen} below the host floor {self.floor_mib} MiB "
                           f"for {now - self.breach_since:.0f}s")

    def run(self) -> None:
        while not self._stop.wait(self.poll_s):
            self.tick()

    def stop(self) -> None:
        self._stop.set()


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("JARVIS_PRIME_URL") or "http://127.0.0.1:8000")
    ap.add_argument("--holder", default=os.environ.get("USER") or os.environ.get("USERNAME") or "gpu-job")
    ap.add_argument("--purpose", default="")
    ap.add_argument("--ttl", type=float, default=120.0, help="lease TTL; renewed every ttl/3 (default 120)")
    ap.add_argument("--drain-timeout", type=float, default=None,
                    help="max wait for in-flight generations (J-Prime default: JPRIME_LEASE_DRAIN_TIMEOUT_S)")
    ap.add_argument("--acquire-timeout", type=float, default=900.0)
    ap.add_argument("--no-host-floor", action="store_true",
                    help="run without watching the host-safe VRAM floor (deliberate override)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command to run while holding the GPU")
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command given (use: gpu_lease.py [opts] -- cmd ...)")

    c = Client(a.url, 30.0)
    body: Dict[str, Any] = {"holder": a.holder, "purpose": a.purpose or " ".join(cmd)[:200], "ttl_s": a.ttl}
    if a.drain_timeout is not None:
        body["drain_timeout_s"] = a.drain_timeout
    try:
        got = c.post("/v1/lease/acquire", body, timeout=a.acquire_timeout)
    except urllib.error.HTTPError as e:
        print(f"gpu_lease: acquire refused: HTTP {e.code} {e.read().decode(errors='replace')}", file=sys.stderr)
        return EX_TEMPFAIL
    except OSError as e:
        print(f"gpu_lease: J-Prime unreachable at {a.url}: {e}", file=sys.stderr)
        return EX_TEMPFAIL
    token = got["token"]
    print(f"gpu_lease: acquired (freed {got.get('freed_mib')} MiB, gpu free {got.get('gpu_free_mib')} MiB)",
          file=sys.stderr, flush=True)

    stop = threading.Event()

    def renew() -> None:
        while not stop.wait(max(5.0, a.ttl / 3)):
            try:
                c.post("/v1/lease/renew", {"token": token, "ttl_s": a.ttl})
            except Exception as exc:  # keep trying; expiry is the backstop
                print(f"gpu_lease: renew failed: {exc}", file=sys.stderr, flush=True)

    t = threading.Thread(target=renew, daemon=True)
    t.start()
    child: Optional[subprocess.Popen] = None
    floor = resolve_floor(got)
    smi = vram_policy.find_nvidia_smi()
    shared = floor.get("profile") == vram_policy.PROFILE_SHARED
    watch: Optional[HostFloorWatch] = None
    breached = threading.Event()

    def breach(msg: str) -> None:
        print(f"gpu_lease: HOST FLOOR BREACH: {msg}", file=sys.stderr, flush=True)
        if floor.get("lease_on_breach", "terminate") != "terminate":
            return
        breached.set()
        if child and child.poll() is None:
            print("gpu_lease: terminating the command to protect the host display", file=sys.stderr, flush=True)
            child.terminate()
            killer = threading.Timer(30.0, lambda: child.poll() is None and child.kill())
            killer.daemon = True
            killer.start()

    def forward(signum, _frame) -> None:
        if child and child.poll() is None:
            child.send_signal(signum)

    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, forward)
    rc = 1
    try:
        if not a.no_host_floor:
            if smi is None and shared:
                print("gpu_lease: shared GPU-PV host and nvidia-smi unreadable: the host floor cannot be "
                      "enforced, refusing to run (use --no-host-floor to override)", file=sys.stderr, flush=True)
                return EX_TEMPFAIL
            watch = HostFloorWatch(probe=lambda: vram_policy.free_vram_mib(smi), floor_mib=int(floor["total_mib"]),
                                   grace_s=float(floor.get("lease_breach_grace_s", 6.0)),
                                   poll_s=float(floor.get("lease_watch_poll_s", 2.0)),
                                   on_breach=breach, blind_is_breach=shared)
            print(f"gpu_lease: host floor {floor['total_mib']} MiB ({floor.get('profile')}); "
                  f"budget {max(0, (got.get('gpu_free_mib') or 0) - int(floor['total_mib']))} MiB",
                  file=sys.stderr, flush=True)
        child = subprocess.Popen(cmd, env=child_env(dict(os.environ), floor, got.get("gpu_free_mib")))
        if watch:
            threading.Thread(target=watch.run, daemon=True).start()
        rc = child.wait()
        if breached.is_set():
            rc = EX_HOST_FLOOR
    finally:
        stop.set()
        if watch:
            watch.stop()
        try:
            out = c.post("/v1/lease/release", {"token": token}, timeout=600.0)
            print(f"gpu_lease: released; J-Prime {out.get('state')} reloaded={out.get('reloaded')}",
                  file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"gpu_lease: release failed ({exc}); the lease will expire in <= {a.ttl:.0f}s",
                  file=sys.stderr, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
