"""Engine tests must not inherit this host's VRAM reserve (GPU-PV profile,
a running Sunshine): pin the engine's admission headroom to a constant."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _hermetic_vram_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JPRIME_ENGINE_VRAM_HEADROOM_MIB", "1024")
