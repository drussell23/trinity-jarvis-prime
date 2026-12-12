"""A port given on the command line is a declaration: the server never moves off it.

2026-11-27: the Body started J-Prime with ``--port 8000``; the port was held,
so run_server.py moved to another and told only itself. Nothing probed there,
the Body started another, and four J-Primes ran. Now a declared port that is
taken ends the server with EADDRINUSE, naming why; only a bare launch (no
``--port``) may still move.
"""
from __future__ import annotations

import errno
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_a_declared_port_that_is_taken_ends_the_server_and_says_so():
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen()
        port = held.getsockname()[1]
        done = subprocess.run([sys.executable, "-B", str(ROOT / "run_server.py"), "--host", "127.0.0.1",
                               "--port", str(port)], cwd=str(ROOT), capture_output=True, text=True, timeout=300,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    out = done.stdout + done.stderr
    assert done.returncode == errno.EADDRINUSE, out[-3000:]
    assert f"Declared port {port} is unavailable" in out
    assert "fallback port" not in out.lower()


def test_no_port_given_is_no_declaration():
    src = (ROOT / "run_server.py").read_text(encoding="utf-8")
    start = src.index('parser.add_argument("--port"')
    assert "default=None" in src[start:src.index("\n", src.index("help=", start))]
    assert "_DEFAULT_PORT = 8000" in src
