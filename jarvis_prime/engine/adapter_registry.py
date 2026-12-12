"""Adapter registry -- J-Prime owns which LoRA its served models carry.

A fine-tune is published TO J-Prime (Reactor-Core uploads the GGUF adapter),
versioned here, and made live by rewriting the model's entry in the declared
models file the model store already reads first. Nothing else changes for a
caller: ``qwen3-coder-ov:30b`` keeps its name and gains new weights.

Contract:

* **Validated from the file's own header, never trusted from the caller:**
  GGUF magic, ``general.type == adapter``, ``adapter.type == lora`` and the
  SAME ``general.architecture`` as the base it is attached to. A LoRA trained
  against another base loads and answers wrongly -- the worst failure shape --
  so a mismatch is refused at publish time.
* **Integrity:** the caller's sha256 must match the bytes received.
* **Publishing never serves.** A published version is a TRIAL: it is served
  only under the model's trial name (:func:`trial_name`, ``<model>:<tag>-trial``),
  where a verifier can measure it, and never under the model's own name. The
  served model changes only through :meth:`activate`, and a trial activates
  only with the verifier's evidence. A crash, an OOM or a restart between
  publish and verification therefore leaves the model serving what it served
  before: there is no window in which unverified weights answer production
  traffic (report item #8).
* **The trial's base is checked by NAME, not only architecture:** two
  fine-tunes of different bases share an architecture, and a LoRA attached to
  the wrong one answers wrongly with full confidence.
* **Versions are kept.** :meth:`activate` records the previous one and
  :meth:`rollback` reactivates it. Files are never overwritten.
* **Reconciled at boot** (:meth:`reconcile`): a trial no verifier finished is
  abandoned, and the declared models file is made to agree with the versions
  record, the one source of truth for what each model serves.
* **Atomic:** the adapter file and the models file are written to a temp path
  and ``os.replace``d, so a crash mid-publish leaves the previous state.

The base an adapter attaches to is the CURRENT model's base, resolved by the
store -- for the Ollama-store model that is its base blob -- so the registry
never needs a second copy of 17 GB of weights.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import gguf_meta
from .model_store import DeclaredModels, ModelStore, canonical_name

logger = logging.getLogger(__name__)


class AdapterRejected(ValueError):
    pass


def _engine_root() -> Path:
    from .engine_pool import default_engine_home
    return default_engine_home().parent


def adapters_dir() -> Path:
    raw = os.environ.get("JPRIME_ENGINE_ADAPTER_DIR", "").strip()
    return Path(raw) if raw else _engine_root() / "adapters"


def declared_models_path() -> Path:
    """The declared-models file: the env the store reads, else J-Prime's own."""
    raw = os.environ.get("JPRIME_ENGINE_MODELS", "").strip()
    return Path(raw) if raw else _engine_root() / "models.yaml"


#: The tag suffix a trial is served under. A trial is reachable for a
#: verifier and invisible to anything asking for the model by its own name.
TRIAL_SUFFIX = "-trial"


def trial_name(name: str) -> str:
    """``qwen3-coder-ov:30b`` -> ``qwen3-coder-ov:30b-trial``."""
    repo, tag = canonical_name(name).rsplit(":", 1)
    return f"{repo}:{tag}{TRIAL_SUFFIX}"


def model_of(name: str) -> str:
    """The model a (possibly trial) name belongs to."""
    canon = canonical_name(name)
    return canon[: -len(TRIAL_SUFFIX)] if canon.endswith(TRIAL_SUFFIX) else canon


#: The statuses a version moves through. A version recorded before statuses
#: existed carries none, and was activated under the old rules: it stays
#: activatable, as it was.
TRIAL, VERIFIED, REJECTED, ABANDONED = "trial", "verified", "rejected", "abandoned"


def _norm(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def _base_names(meta: Dict[str, Any], prefix: str) -> List[str]:
    """Every name a GGUF gives a base under ``<prefix>``: its own name and
    basename, and its declared base models (name, and the repo a URL names)."""
    names = [meta.get(f"{prefix}name"), meta.get(f"{prefix}basename")]
    count = int(meta.get(f"{prefix}base_model.count") or 0) or (
        1 if meta.get(f"{prefix}base_model.0.name") else 0)
    for i in range(count):
        names.append(meta.get(f"{prefix}base_model.{i}.name"))
        url = str(meta.get(f"{prefix}base_model.{i}.repo_url") or "")
        if url:
            names.append(url.rstrip("/").rsplit("/", 1)[-1])
    return [n for n in (_norm(x) for x in names) if n]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", canonical_name(name))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class AdapterRegistry:
    def __init__(self, store: ModelStore) -> None:
        self.store = store

    # ---------------------------------------------------------------- state
    def _versions_path(self, name: str) -> Path:
        return adapters_dir() / _safe(name) / "versions.json"

    def versions(self, name: str) -> Dict[str, Any]:
        """The model's versions record. Asked for by its TRIAL name, the
        record as that name serves it: the trial is what is active there, so
        a verifier reading the served identity sees the version it measures."""
        model = model_of(name)
        try:
            state = json.loads(self._versions_path(model).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {"model": model, "active": None, "versions": []}
        if canonical_name(name) != model:
            state = {**state, "model": canonical_name(name), "active": state.get("trial"),
                     "serves": "trial", "trial_of": model}
        return state

    def _save_versions(self, name: str, data: Dict[str, Any]) -> None:
        _atomic_write(self._versions_path(name), json.dumps(data, indent=2).encode())

    def _declared(self) -> Dict[str, Any]:
        import yaml
        try:
            return yaml.safe_load(declared_models_path().read_text(encoding="utf-8")) or {}
        except OSError:
            return {}

    def _write_declared(self, entry: Dict[str, Any]) -> None:
        import yaml
        data = self._declared()
        models = [m for m in (data.get("models") or [])
                  if canonical_name(str(m.get("name", ""))) != canonical_name(entry["name"])]
        models.append(entry)
        data["models"] = models
        _atomic_write(declared_models_path(), yaml.safe_dump(data, sort_keys=False).encode())
        # The store reads the declared file from the env path; make sure that
        # is THIS file for the life of the process.
        os.environ.setdefault("JPRIME_ENGINE_MODELS", str(declared_models_path()))
        self.store.declared = DeclaredModels(declared_models_path())

    def _drop_declared(self, name: str) -> None:
        import yaml
        data = self._declared()
        models = data.get("models") or []
        kept = [m for m in models if canonical_name(str(m.get("name", ""))) != canonical_name(name)]
        if len(kept) != len(models):
            data["models"] = kept
            _atomic_write(declared_models_path(), yaml.safe_dump(data, sort_keys=False).encode())
            self.store.declared = DeclaredModels(declared_models_path())

    def _abandon(self, state: Dict[str, Any], why: str) -> Optional[str]:
        """End the model's unfinished trial: its weights deleted, its record
        kept as ABANDONED, its trial entry gone. The served model is not
        touched -- it never served the trial."""
        version = state.get("trial")
        if not version:
            return None
        for v in state["versions"]:
            if v["version"] == version:
                for p in v.get("adapters") or []:
                    if Path(p).resolve().is_relative_to(adapters_dir().resolve()):
                        Path(p).unlink(missing_ok=True)
                v.update({"status": ABANDONED, "abandoned_at": time.time(), "reason": why[:500],
                          "adapters": []})
        state["trial"] = None
        self._drop_declared(trial_name(state.get("model") or ""))
        return version

    def reconcile(self) -> List[Dict[str, Any]]:
        """Boot: make what is declared agree with what was decided.

        * A trial still open was never finished by its verifier -- the engine
          went down mid-verification, or the verifier did. It is abandoned,
          loudly. Nothing it could have done reached the model's own name.
        * Each managed model's declared entry is rewritten from its versions
          record when they disagree (a crash between the two writes of an
          activation): the record decides.
        NEVER raises; returns what it changed."""
        changed: List[Dict[str, Any]] = []
        root = adapters_dir()
        if not root.is_dir():
            return changed
        declared = {canonical_name(str(m.get("name", ""))): m
                    for m in (self._declared().get("models") or []) if isinstance(m, dict)}
        for vfile in sorted(root.glob("*/versions.json")):
            try:
                state = json.loads(vfile.read_text(encoding="utf-8"))
                name = canonical_name(str(state.get("model") or ""))
                if not name or not state.get("base_model"):
                    continue
                if state.get("trial"):
                    version = self._abandon(state, "no verifier finished it before the engine restarted")
                    self._save_versions(name, state)
                    logger.error("[Adapters] %s: trial %s was never verified; ABANDONED at boot. "
                                 "%s still serves %s.", name, version, name, state.get("active"))
                    changed.append({"model": name, "abandoned": version})
                entry = next((v for v in state["versions"] if v["version"] == state.get("active")), None)
                if entry is None:
                    continue
                want = [str(p) for p in entry.get("adapters") or []]
                have = [str(p) for p in (declared.get(name) or {}).get("adapters") or []]
                if have != want and (name in declared or state.get("active") != "origin"):
                    self._write_declared({"name": name, "model": state["base_model"], "adapters": want,
                                          "projector": None, "defaults": state.get("defaults") or {}})
                    logger.error("[Adapters] %s: declared adapters disagreed with the record; now "
                                 "serving the recorded %s", name, state.get("active"))
                    changed.append({"model": name, "restored": state.get("active")})
            except Exception as exc:  # noqa: BLE001 -- one bad record must not stop the boot
                logger.error("[Adapters] reconcile of %s failed: %s", vfile, exc)
        return changed

    # ---------------------------------------------------------------- declare
    def declare(self, *, name: str, model: Path, projector: Optional[Path] = None,
                defaults: Optional[Dict[str, Any]] = None,
                sha256: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Declare a model the store serves by name, VERIFIED before it is.

        The declared file is the store's first answer for ``name``, so a
        wrong file here is served confidently. Each file must be a GGUF; the
        model must be a language model and the projector a vision encoder
        (llama.cpp's ``clip`` architecture). An Ollama-format combined file,
        which embeds its vision tower where llama.cpp cannot load it, has no
        separate projector and is refused for vision here, not at load time.
        ``sha256`` (path -> digest) pins the bytes when the publisher states
        them. Raises :class:`AdapterRejected`.
        """
        model = Path(model)
        files = [("model", model)] + ([("projector", Path(projector))] if projector else [])
        for role, path in files:
            if not path.is_file():
                raise AdapterRejected(f"{role} file missing: {path}")
            arch = str(gguf_meta.read_metadata(path).get("general.architecture") or "")
            if not arch:
                raise AdapterRejected(f"{role} is not a readable GGUF: {path}")
            if (role == "projector") != (arch == "clip"):
                need = "a projector must be" if role == "projector" else "a model must not be"
                raise AdapterRejected(f"{role} {path.name} has architecture {arch!r}; {need} 'clip'")
        for path_str, want in (sha256 or {}).items():
            got = _sha256(Path(path_str))
            if got != want.lower():
                raise AdapterRejected(f"sha256 mismatch for {path_str}: {got} != {want}")
        entry = {"name": canonical_name(name), "model": str(model), "adapters": [],
                 "projector": str(projector) if projector else None, "defaults": dict(defaults or {})}
        self._write_declared(entry)
        logger.warning("[Registry] declared %s -> %s%s", entry["name"], model.name,
                       f" + {Path(projector).name}" if projector else "")
        return entry

    # ---------------------------------------------------------------- publish
    def _validate(self, base_model: Path, adapter: Path) -> Dict[str, Any]:
        meta = gguf_meta.read_metadata(adapter)
        if not meta:
            raise AdapterRejected("not a readable GGUF")
        if meta.get("general.type") != "adapter" or meta.get("adapter.type") != "lora":
            raise AdapterRejected(f"not a LoRA adapter (general.type={meta.get('general.type')!r}, "
                                  f"adapter.type={meta.get('adapter.type')!r})")
        base_meta = gguf_meta.read_metadata(base_model)
        base_arch = base_meta.get("general.architecture")
        if meta.get("general.architecture") != base_arch:
            raise AdapterRejected(f"architecture mismatch: adapter {meta.get('general.architecture')!r} "
                                  f"vs base {base_arch!r}")
        return meta

    @staticmethod
    def _check_base(meta: Dict[str, Any], base_model: Path, source: Dict[str, Any]) -> str:
        """The base the adapter was trained on must be the base it attaches
        to. What it says it was trained on: the converter's
        ``general.base_model.*`` record, else the publisher's ``source.base``.
        What the base is: its own ``general.name``/``basename`` and the bases
        IT declares (a served model is often itself a fine-tune). One shared
        name is a match. An adapter that names no base cannot be checked, and
        is refused: "the same architecture" is how a wrong base gets in."""
        claimed = [n for n in (_norm(x) for x in (
            meta.get("general.base_model.0.name"),
            str(meta.get("general.base_model.0.repo_url") or "").rstrip("/").rsplit("/", 1)[-1],
            str((source or {}).get("base") or "").rstrip("/").rsplit("/", 1)[-1])) if n]
        if not claimed:
            raise AdapterRejected("the adapter names no base model (no general.base_model.* in the "
                                  "file, no source.base from the publisher); its base cannot be checked")
        actual = _base_names(gguf_meta.read_metadata(base_model), "general.")
        if not actual:
            raise AdapterRejected(f"the base {base_model.name} records no name to check the adapter against")
        if not set(claimed) & set(actual):
            raise AdapterRejected(f"base mismatch: the adapter was trained on {sorted(set(claimed))}, "
                                  f"the served base is {sorted(set(actual))}")
        return next(iter(set(claimed) & set(actual)))

    def publish(self, name: str, data: bytes, *, sha256: str,
                source: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Store and validate a new adapter for ``name`` as a TRIAL: served
        only under :func:`trial_name`, never as ``name`` itself. One trial at
        a time per model; a new one replaces an unfinished one (abandoned)."""
        name = canonical_name(name)
        digest = hashlib.sha256(data).hexdigest()
        if not sha256 or digest != sha256.lower():
            raise AdapterRejected(f"sha256 mismatch: received {digest}, declared {sha256!r}")
        current = self.store.resolve(name)
        if current is None:
            raise AdapterRejected(f"unknown model {name!r}: publish an adapter onto a served model")
        state = self.versions(name)
        base = Path(state.get("base_model") or current.model_path)
        version = f"{time.strftime('%Y%m%d-%H%M%S')}-{digest[:12]}"
        path = adapters_dir() / _safe(name) / f"{version}.gguf"
        _atomic_write(path, data)
        try:
            meta = self._validate(base, path)
            matched = self._check_base(meta, base, source or {})
        except AdapterRejected:
            path.unlink(missing_ok=True)
            raise
        if not state["versions"]:
            # Remember what the model carried BEFORE J-Prime first managed it,
            # so the very first fine-tune is also reversible.
            state["base_model"] = str(base)
            state["defaults"] = dict(current.defaults)
            state["versions"].append({"version": "origin", "adapters": [str(p) for p in current.adapter_paths],
                                      "sha256": "", "published_at": None, "source": {"from": current.source}})
            state["active"] = "origin"
        if state.get("trial"):
            self._abandon(state, "superseded by a newer trial")
        state["versions"].append({"version": version, "adapters": [str(path)], "sha256": digest,
                                  "published_at": time.time(), "source": source or {},
                                  "base_model_name": meta.get("general.base_model.0.name", ""),
                                  "base_match": matched, "status": TRIAL})
        state["trial"] = version
        # The record first, then the serving entry: a crash between the two
        # leaves a trial with no entry, which reconcile() abandons.
        self._save_versions(name, state)
        self._write_declared({"name": trial_name(name), "model": state["base_model"], "adapters": [str(path)],
                              "projector": None, "defaults": state.get("defaults") or {}})
        logger.warning("[Adapters] %s: published %s as a TRIAL (served as %s, not as %s)",
                       name, version, trial_name(name), name)
        return {"model": name, "version": version, "evaluate_as": trial_name(name),
                "active": state["active"], "status": TRIAL}

    def activate(self, name: str, version: str, *,
                 verification: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Serve ``version`` as ``name``. A trial activates only with the
        verifier's evidence (``verification``), which is kept with it."""
        name = model_of(name)
        state = self.versions(name)
        entry = next((v for v in state["versions"] if v["version"] == version), None)
        if entry is None:
            raise AdapterRejected(f"{name}: no version {version!r}")
        status = entry.get("status")
        if status in (REJECTED, ABANDONED):
            raise AdapterRejected(f"{name}: version {version} was {status} ({entry.get('reason', '')[:120]})")
        if status == TRIAL:
            if not isinstance(verification, dict) or not verification:
                raise AdapterRejected(f"{name}: {version} is an unverified trial; it activates only "
                                      "with the verifier's evidence")
            entry.update({"status": VERIFIED, "verified_at": time.time(), "verification": verification})
            state["trial"] = None
        previous = state.get("active")
        if previous != version:
            state["previous"] = previous
        state["active"] = version
        # Record first: reconcile() makes the declared file follow it.
        self._save_versions(name, state)
        self._write_declared({"name": name, "model": state["base_model"], "adapters": entry["adapters"],
                              "projector": None, "defaults": state.get("defaults") or {}})
        self._drop_declared(trial_name(name))
        logger.warning("[Adapters] %s: ACTIVE %s (previous %s)", name, version, previous)
        return {"model": name, "active": version, "previous": state.get("previous")}

    def rollback(self, name: str) -> Dict[str, Any]:
        state = self.versions(model_of(name))
        prev = state.get("previous")
        if not prev:
            raise AdapterRejected(f"{name}: nothing to roll back to")
        return self.activate(name, prev)

    def reject(self, name: str, version: str, reason: str) -> Dict[str, Any]:
        """A version proved bad: DELETE its weights, record why, and if it was
        active put the newest remaining good version back (never another
        rejected one). The record stays -- an audit of what was refused --
        but the file cannot be activated again by anyone."""
        name = model_of(name)
        state = self.versions(name)
        entry = next((v for v in state["versions"] if v["version"] == version), None)
        if entry is None:
            raise AdapterRejected(f"{name}: no version {version!r}")
        if state.get("trial") == version:
            state["trial"] = None
            self._drop_declared(trial_name(name))
        if version == "origin":
            raise AdapterRejected("the origin version is the fallback of last resort; it is never deleted")
        for p in entry.get("adapters") or []:
            # Only files this registry owns; origin's blobs belong to their store.
            if Path(p).resolve().is_relative_to(adapters_dir().resolve()):
                Path(p).unlink(missing_ok=True)
        entry.update({"status": "rejected", "rejected_at": time.time(), "reason": reason[:500],
                      "adapters": []})
        restored = None
        if state.get("active") == version:
            good = [v for v in state["versions"] if v.get("status") != "rejected" and v["version"] != version]
            prev = state.get("previous")
            target = prev if any(v["version"] == prev for v in good) else (good[-1]["version"] if good else None)
            if target is None:
                raise AdapterRejected(f"{name}: no good version left to serve")
            self._save_versions(name, state)
            restored = self.activate(name, target)
            state = self.versions(name)
        state["previous"] = None if state.get("previous") == version else state.get("previous")
        self._save_versions(name, state)
        logger.error("[Adapters] %s: REJECTED %s (%s); serving %s", name, version, reason[:200], state["active"])
        return {"model": name, "rejected": version, "active": state["active"], "restored": restored}
