"""Separate two-step confirmed control service for OAra Gym (``gym:control``).

Never runs inside the read-only status process. Enforces every safety invariant:
- Host-side off-switch: refuses every write unless ``<control_dir>/ENABLED``
  exists and ``<control_dir>/STOP`` does NOT exist.
- Two-step confirmation:
    1. ``POST /v1/control/intent {action, candidate?}`` runs dry-run plan and
       returns ``intent_id``, ``plan_sha256``, summary, and 120 s ``expires_at``.
    2. ``POST /v1/control/confirm {intent_id, plan_sha256}`` re-runs dry-run
       and executes ONLY if unexpired, single-use, and ``plan_sha256`` matches
       (otherwise refuses with ``409 plan_changed``).
- Narrow verb allowlist: ``promote`` and ``rollback`` only; unknown candidates
  refused.
- Rate limits: at most 1 confirmed action per ``min_interval_s`` (default 600 s)
  and at most ``max_per_day`` (default 6) per rolling 24 hours.
- Counts/codes-only audit log in ``<control_dir>/control-audit.jsonl`` (never
  logs tokens or free text).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from oara_gym import __version__
from oara_gym.config import GymConfig

_NO_STORE = {"Cache-Control": "no-store"}
ALLOWED_ACTIONS = frozenset({"promote", "rollback"})


@dataclass
class _Intent:
    intent_id: str
    action: str
    candidate: str | None
    plan_sha256: str
    summary: dict[str, Any]
    expires_at: float
    used: bool = False


class ControlPlanner:
    """Pluggable planner/executor interface (fakeable in tests, wired to promote.py on hosts)."""

    def candidates(self) -> list[str]:
        return []

    def dry_run(self, action: str, candidate: str | None) -> dict[str, Any]:
        return {
            "action": action,
            "candidate": candidate,
            "rollback_available": True,
            "steps": [f"{action}:validate", f"{action}:apply", f"{action}:verify"],
        }

    def execute(self, action: str, candidate: str | None) -> dict[str, Any]:
        return {"status": "started", "action": action, "candidate": candidate}


def _plan_hash(plan: dict[str, Any]) -> str:
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_bearer(request: Request, expected: str) -> bool:
    if not expected:
        return False  # Control service fails CLOSED if no control token is configured!
    auth = request.headers.get("authorization") or ""
    if not auth.lower().startswith("bearer "):
        return False
    return hmac.compare_digest(auth[7:].strip(), expected)


def create_control_app(
    cfg: GymConfig,
    *,
    planner: ControlPlanner | None = None,
    clock: Callable[[], float] = time.time,
) -> FastAPI:
    app = FastAPI(title="OAra Gym Control", version=__version__)
    if planner is None:
        from oara_gym.promote import LocalModelPlanner

        pl: ControlPlanner = LocalModelPlanner(cfg)
    else:
        pl = planner
    intents: dict[str, _Intent] = {}
    confirmed_times: list[float] = []

    def _audit(phase: str, action: str, candidate: str | None, plan_hash: str | None, outcome: str) -> None:
        cfg.control_dir.mkdir(parents=True, exist_ok=True)
        rec = {
            "at": datetime.fromtimestamp(clock(), tz=timezone.utc).isoformat(timespec="seconds"),
            "phase": phase,
            "action": action,
            "candidate": candidate,
            "plan_sha256": plan_hash,
            "outcome": outcome,
        }
        with (cfg.control_dir / "control-audit.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _check_host_switch() -> str | None:
        if (cfg.control_dir / "STOP").is_file():
            return "control_stopped"
        if not (cfg.control_dir / "ENABLED").is_file():
            return "control_disabled"
        return None

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "service": "oara-gym-control", "switch": _check_host_switch() or "enabled"},
            headers=_NO_STORE,
        )

    @app.post("/v1/control/intent")
    async def create_intent(request: Request) -> JSONResponse:
        if not _check_bearer(request, cfg.control_service.expected_token()):
            return JSONResponse({"error": "unauthorized"}, status_code=401, headers=_NO_STORE)
        sw = _check_host_switch()
        if sw:
            _audit("intent", "unknown", None, None, sw)
            return JSONResponse({"error": sw}, status_code=403, headers=_NO_STORE)

        body = await request.json()
        action = str(body.get("action") or "")
        candidate = body.get("candidate")
        if action not in ALLOWED_ACTIONS:
            _audit("intent", action, candidate, None, "invalid_action")
            return JSONResponse({"error": "invalid_action"}, status_code=400, headers=_NO_STORE)

        if action == "promote":
            cands = pl.candidates()
            if not candidate or candidate not in cands:
                _audit("intent", action, str(candidate), None, "unknown_candidate")
                return JSONResponse({"error": "unknown_candidate", "candidates": cands}, status_code=400, headers=_NO_STORE)

        plan = pl.dry_run(action, candidate)
        ph = _plan_hash(plan)
        iid = secrets.token_hex(12)
        now = clock()
        exp = now + cfg.control_service.intent_ttl_s
        intents[iid] = _Intent(intent_id=iid, action=action, candidate=candidate, plan_sha256=ph, summary=plan, expires_at=exp)
        _audit("intent", action, candidate, ph, "planned")
        return JSONResponse(
            {
                "intent_id": iid,
                "plan_sha256": ph,
                "plan": plan,
                "expires_at": datetime.fromtimestamp(exp, tz=timezone.utc).isoformat(timespec="seconds"),
            },
            headers=_NO_STORE,
        )

    @app.post("/v1/control/confirm")
    async def confirm_intent(request: Request) -> JSONResponse:
        if not _check_bearer(request, cfg.control_service.expected_token()):
            return JSONResponse({"error": "unauthorized"}, status_code=401, headers=_NO_STORE)
        sw = _check_host_switch()
        if sw:
            _audit("confirm", "unknown", None, None, sw)
            return JSONResponse({"error": sw}, status_code=403, headers=_NO_STORE)

        body = await request.json()
        iid = str(body.get("intent_id") or "")
        req_hash = str(body.get("plan_sha256") or "")
        intent = intents.get(iid)
        if intent is None:
            _audit("confirm", "unknown", None, req_hash or None, "unknown_intent")
            return JSONResponse({"error": "unknown_intent"}, status_code=404, headers=_NO_STORE)
        if intent.used:
            _audit("confirm", intent.action, intent.candidate, intent.plan_sha256, "already_used")
            return JSONResponse({"error": "already_used"}, status_code=409, headers=_NO_STORE)

        now = clock()
        if now > intent.expires_at:
            intent.used = True
            _audit("confirm", intent.action, intent.candidate, intent.plan_sha256, "expired")
            return JSONResponse({"error": "intent_expired"}, status_code=410, headers=_NO_STORE)

        # Rate limits
        recent_24h = [t for t in confirmed_times if (now - t) < 86400]
        confirmed_times[:] = recent_24h
        if recent_24h and (now - recent_24h[-1]) < cfg.control_service.min_interval_s:
            _audit("confirm", intent.action, intent.candidate, intent.plan_sha256, "rate_limited_interval")
            return JSONResponse({"error": "rate_limited"}, status_code=429, headers=_NO_STORE)
        if len(recent_24h) >= cfg.control_service.max_per_day:
            _audit("confirm", intent.action, intent.candidate, intent.plan_sha256, "rate_limited_daily")
            return JSONResponse({"error": "rate_limited"}, status_code=429, headers=_NO_STORE)

        # Re-run dry-run and verify plan hash is unchanged
        fresh_plan = pl.dry_run(intent.action, intent.candidate)
        fresh_hash = _plan_hash(fresh_plan)
        if req_hash != intent.plan_sha256 or fresh_hash != intent.plan_sha256:
            intent.used = True
            _audit("confirm", intent.action, intent.candidate, fresh_hash, "plan_changed")
            return JSONResponse({"error": "plan_changed"}, status_code=409, headers=_NO_STORE)

        intent.used = True
        confirmed_times.append(now)
        res = pl.execute(intent.action, intent.candidate)
        _audit("confirm", intent.action, intent.candidate, fresh_hash, "started")
        return JSONResponse(res, headers=_NO_STORE)

    return app
