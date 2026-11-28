"""Concrete local model promote/rollback planner for OAra Gym's two-step control service.

Manages candidate GGUF models under ``<models_dir>/candidates/`` and atomically
swaps ``<models_dir>/active.gguf`` (preserving ``<models_dir>/previous.gguf``
for one-step rollback) + ``<models_dir>/active.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oara_gym.config import GymConfig
from oara_gym.control import ControlPlanner


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_symlink(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = link_path.with_name(f".{link_path.name}.tmp.{os.getpid()}")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    tmp.symlink_to(target.resolve())
    tmp.replace(link_path)


class LocalModelPlanner(ControlPlanner):
    """Filesystem-backed ``ControlPlanner`` for local GGUF promote and rollback.

    Candidates live in ``<models_dir>/candidates/<name>.gguf``. When
    *require_passing_gate* is True (default), each candidate must also have a
    passing sibling ``<name>.gate.json`` (or ``gate-verdict.json`` inside a
    candidate subdirectory) with ``{"passed": true}`` to be eligible.
    """

    def __init__(self, cfg: GymConfig, *, require_passing_gate: bool = True) -> None:
        self._cfg = cfg
        self._require_gate = require_passing_gate

    @property
    def candidates_dir(self) -> Path:
        return self._cfg.models_dir / "candidates"

    @property
    def active_link(self) -> Path:
        return self._cfg.models_dir / "active.gguf"

    @property
    def previous_link(self) -> Path:
        return self._cfg.models_dir / "previous.gguf"

    @property
    def state_file(self) -> Path:
        return self._cfg.models_dir / "active.json"

    def _gate_passed(self, cand_path: Path) -> bool:
        if not self._require_gate:
            return True
        gate_file = cand_path.with_suffix(".gate.json")
        if not gate_file.is_file():
            return False
        try:
            data = json.loads(gate_file.read_text(encoding="utf-8"))
            return isinstance(data, dict) and data.get("passed") is True
        except Exception:
            return False

    def _resolve_candidate(self, name: str) -> Path | None:
        if "/" in name or "\\" in name or ".." in name:
            return None
        cand = self.candidates_dir / name
        if cand.is_file() and cand.suffix == ".gguf":
            return cand
        cand_gguf = self.candidates_dir / f"{name}.gguf"
        if cand_gguf.is_file():
            return cand_gguf
        return None

    def candidates(self) -> list[str]:
        if not self.candidates_dir.is_dir():
            return []
        out: list[str] = []
        for p in sorted(self.candidates_dir.glob("*.gguf")):
            if self._gate_passed(p):
                out.append(p.name)
        return out

    def _current_target(self, link: Path) -> str | None:
        if link.is_symlink() or link.is_file():
            try:
                return link.resolve().name
            except OSError:
                return None
        return None

    def dry_run(self, action: str, candidate: str | None) -> dict[str, Any]:
        current = self._current_target(self.active_link)
        previous = self._current_target(self.previous_link)

        if action == "promote":
            cand_path = self._resolve_candidate(candidate or "")
            if cand_path is None:
                raise ValueError(f"candidate not found: {candidate!r}")
            return {
                "action": "promote",
                "candidate": cand_path.name,
                "candidate_sha256": _sha256_file(cand_path),
                "gate_passed": self._gate_passed(cand_path),
                "current_active": current,
                "rollback_available": current is not None,
                "steps": ["validate_candidate", "save_previous", "swap_active_symlink", "write_active_state"],
            }

        if action == "rollback":
            return {
                "action": "rollback",
                "candidate": previous,
                "current_active": current,
                "rollback_available": previous is not None,
                "steps": ["verify_previous", "swap_active_symlink", "write_active_state"],
            }

        raise ValueError(f"unsupported action: {action!r}")

    def execute(self, action: str, candidate: str | None) -> dict[str, Any]:
        now_iso = datetime.now(tz=timezone.utc).isoformat(timespec="seconds")

        if action == "promote":
            cand_path = self._resolve_candidate(candidate or "")
            if cand_path is None or not self._gate_passed(cand_path):
                return {"status": "refused", "reason": "candidate_unavailable_or_unverified"}
            if self.active_link.is_symlink() or self.active_link.is_file():
                _atomic_symlink(self.active_link.resolve(), self.previous_link)
            _atomic_symlink(cand_path, self.active_link)
            state = {
                "active": cand_path.name,
                "sha256": _sha256_file(cand_path),
                "previous": self._current_target(self.previous_link),
                "updated_at": now_iso,
                "action": "promote",
            }
            self.state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            return {"status": "completed", **state}

        if action == "rollback":
            if not (self.previous_link.is_symlink() or self.previous_link.is_file()):
                return {"status": "refused", "reason": "no_previous_model"}
            prev_target = self.previous_link.resolve()
            if not prev_target.is_file():
                return {"status": "refused", "reason": "previous_target_missing"}
            _atomic_symlink(prev_target, self.active_link)
            state = {
                "active": prev_target.name,
                "sha256": _sha256_file(prev_target),
                "previous": prev_target.name,
                "updated_at": now_iso,
                "action": "rollback",
            }
            self.state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            return {"status": "completed", **state}

        return {"status": "refused", "reason": "invalid_action"}
