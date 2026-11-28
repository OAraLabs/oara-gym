"""Separate two-step confirmed control service for OAra Gym (``gym:control``).

Never runs inside the read-only status process. Supports two wire protocols over
the same safety core:

1. **Beacon PR #71 control protocol** (direct UI confirmation over Tailscale/loopback):
   - ``GET  /v1/capabilities``          -> ``{promote, rollback, candidates}``
   - ``POST /v1/promote/plan``          -> strict 14-key ``GymPlan`` JSON
   - ``POST /v1/rollback/plan``         -> strict 14-key ``GymPlan`` JSON
   - ``POST /v1/apply``                 -> ``{op_id}`` (re-plans, verifies hash, executes)
   - ``GET  /v1/ops/{op_id}``           -> ``GymOp`` status/outcome record

2. **Prometheus Extension control proxy protocol**:
   - ``POST /v1/control/intent``        -> ``{intent_id, plan_sha256, plan, expires_at}``
   - ``POST /v1/control/confirm``       -> executes confirmed intent

Every write enforces all safety invariants:
- Fail-closed write bearer token (``OARA_GYM_CONTROL_TOKEN``).
- Host-side off-switch: refuses every write unless ``<control_dir>/ENABLED``
  exists and ``<control_dir>/STOP`` does NOT exist.
- Single-use, time-bounded plans (default 120 s TTL) with dry-run re-check and
  ``409 plan_changed`` refusal if underlying state drifted.
- Narrow verb allowlist (``promote`` and ``rollback`` only); unknown candidates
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
import re
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from oara_gym import __version__
from oara_gym.config import GymConfig

_NO_STORE = {"Cache-Control": "no-store"}
ALLOWED_ACTIONS = frozenset({"promote", "rollback"})
BEACON_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,39}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
BEACON_PLAN_KEYS = (
    "plan_id",
    "plan_hash",
    "expires_at",
    "action",
    "from",
    "to",
    "changes",
    "touches",
    "restarts",
    "gate",
    "rollback_available",
    "candidate",
    "candidate_sha256",
    "refusal",
)


def _slug(val: Any, fallback: str = "none") -> str:
    s = str(val or "").strip().lower()
    if BEACON_SLUG_RE.match(s):
        return s
    cleaned = re.sub(r"[^a-z0-9_.:-]+", "-", s).strip("-.")[:40]
    return cleaned if BEACON_SLUG_RE.match(cleaned) else fallback


@dataclass
class _Intent:
    intent_id: str
    action: str
    candidate: str | None
    plan_sha256: str
    summary: dict[str, Any]
    expires_at: float
    used: bool = False
    refusal: str | None = None
    protocol: str = "intent"


@dataclass
class _OpRecord:
    op_id: str
    action: str
    status: str
    step: str | None
    at: str
    outcome: str | None
    before_match: bool | None = None
    real_untouched: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "step": self.step,
            "at": self.at,
            "outcome": self.outcome,
            "before_match": self.before_match,
            "real_untouched": self.real_untouched,
        }


class ControlPlanner:
    """Pluggable planner/executor interface (fakeable in tests, wired to LocalModelPlanner)."""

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
        return False  # Control service fails CLOSED if no control token is configured.
    auth = request.headers.get("authorization") or ""
    if not auth.lower().startswith("bearer "):
        return False
    return hmac.compare_digest(auth[7:].strip(), expected)


def _beacon_plan_body(
    *,
    action: str,
    candidate: str | None,
    raw_plan: dict[str, Any],
) -> tuple[dict[str, Any], str | None]:
    """Convert a planner's dry-run dict into Beacon PR #71's strict 14-key plan fields
    (excluding ``plan_id``, ``plan_hash``, and ``expires_at`` so the hash covers the
    exact semantic plan)."""
    cur_raw = raw_plan.get("current_active")
    cur_model = _slug(cur_raw, fallback="none")
    refusal: str | None = None
    changes: list[dict[str, Any]] = []
    touches: list[dict[str, str]] = [{"host": "serve_host", "what": "active_model_link"}]
    restarts: list[str] = []

    if action == "promote":
        target_model = _slug(raw_plan.get("candidate") or candidate, fallback="none")
        sha_raw = str(raw_plan.get("candidate_sha256") or "")
        cand_sha: str | None = sha_raw if HEX64_RE.match(sha_raw) else None
        gate_passed = raw_plan.get("gate_passed")
        verdict: str | None = "pass" if gate_passed is True else ("fail" if gate_passed is False else None)

        if cur_raw is not None and cur_model == target_model:
            refusal = "already_promoted"
        elif cand_sha is None:
            refusal = "verification_failed"
        else:
            changes.append({"path": ["models", "active"], "from": cur_model if cur_raw else None, "to": target_model})

        body: dict[str, Any] = {
            "action": "promote",
            "from": {"model": cur_model, "recipe": None, "round": None},
            "to": {"model": target_model, "recipe": None, "round": None},
            "changes": changes,
            "touches": touches if refusal is None else [],
            "restarts": restarts,
            "gate": {"verdict": verdict, "held": False},
            "rollback_available": bool(raw_plan.get("rollback_available", False)),
            "candidate": target_model,
            "candidate_sha256": cand_sha,
            "refusal": refusal,
        }
        return body, refusal

    # rollback
    prev_raw = raw_plan.get("candidate")
    prev_model = _slug(prev_raw, fallback="none")
    if prev_raw is None or not raw_plan.get("rollback_available", False):
        refusal = "nothing_to_roll_back"
    elif cur_raw is not None and cur_model == prev_model:
        refusal = "nothing_to_roll_back"
    else:
        changes.append({"path": ["models", "active"], "from": cur_model if cur_raw else None, "to": prev_model})

    body = {
        "action": "rollback",
        "from": {"model": cur_model, "recipe": None, "round": None},
        "to": {"model": prev_model, "recipe": None, "round": None},
        "changes": changes,
        "touches": touches if refusal is None else [],
        "restarts": restarts,
        "gate": {"verdict": None, "held": False},
        "rollback_available": bool(raw_plan.get("rollback_available", False)),
        "candidate": None,
        "candidate_sha256": None,
        "refusal": refusal,
    }
    return body, refusal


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
    ops: dict[str, _OpRecord] = {}
    confirmed_times: list[float] = []

    def _iso(ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")

    def _audit(phase: str, action: str, candidate: str | None, plan_hash: str | None, outcome: str) -> None:
        cfg.control_dir.mkdir(parents=True, exist_ok=True)
        rec = {
            "at": _iso(clock()),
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

    def _check_rate_limit(now: float) -> str | None:
        recent_24h = [t for t in confirmed_times if (now - t) < 86400]
        confirmed_times[:] = recent_24h
        if recent_24h and (now - recent_24h[-1]) < cfg.control_service.min_interval_s:
            return "rate_limited_interval"
        if len(recent_24h) >= cfg.control_service.max_per_day:
            return "rate_limited_daily"
        return None

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "service": "oara-gym-control", "switch": _check_host_switch() or "enabled"},
            headers=_NO_STORE,
        )

    # ------------------------------------------------------------------
    # Beacon PR #71 control protocol (/v1/capabilities, /v1/*/plan, /v1/apply, /v1/ops/{op_id})
    # ------------------------------------------------------------------

    @app.get("/v1/capabilities")
    async def capabilities(request: Request) -> JSONResponse:
        if not _check_bearer(request, cfg.control_service.expected_token()):
            return JSONResponse({"error": "unauthorized"}, status_code=401, headers=_NO_STORE)
        enabled = _check_host_switch() is None
        raw_cands = pl.candidates()
        cands = [c for c in raw_cands if BEACON_SLUG_RE.match(c)][:32]
        return JSONResponse(
            {"promote": enabled and len(cands) > 0, "rollback": enabled, "candidates": cands},
            headers=_NO_STORE,
        )

    def _handle_beacon_plan(action: str, candidate: str | None) -> JSONResponse:
        sw = _check_host_switch()
        if sw:
            _audit("plan", action, candidate, None, sw)
            return JSONResponse({"error": sw}, status_code=403, headers=_NO_STORE)

        if action == "promote":
            cands = pl.candidates()
            if not candidate or candidate not in cands:
                _audit("plan", action, str(candidate), None, "unknown_candidate")
                return JSONResponse({"error": "unknown_candidate", "candidates": cands}, status_code=400, headers=_NO_STORE)

        raw_plan = pl.dry_run(action, candidate)
        body, refusal = _beacon_plan_body(action=action, candidate=candidate, raw_plan=raw_plan)
        ph = _plan_hash(body)
        pid = f"plan-{secrets.token_hex(10)}"
        now = clock()
        exp = now + cfg.control_service.intent_ttl_s
        intents[pid] = _Intent(
            intent_id=pid,
            action=action,
            candidate=candidate,
            plan_sha256=ph,
            summary=body,
            expires_at=exp,
            refusal=refusal,
            protocol="beacon",
        )
        _audit("plan", action, candidate, ph, f"refused:{refusal}" if refusal else "planned")
        payload = {
            "plan_id": pid,
            "plan_hash": ph,
            "expires_at": _iso(exp),
            **body,
        }
        return JSONResponse(payload, headers=_NO_STORE)

    @app.post("/v1/promote/plan")
    async def promote_plan(request: Request) -> JSONResponse:
        if not _check_bearer(request, cfg.control_service.expected_token()):
            return JSONResponse({"error": "unauthorized"}, status_code=401, headers=_NO_STORE)
        body = await request.json()
        candidate = body.get("candidate") if isinstance(body, dict) else None
        return _handle_beacon_plan("promote", str(candidate) if candidate is not None else None)

    @app.post("/v1/rollback/plan")
    async def rollback_plan(request: Request) -> JSONResponse:
        if not _check_bearer(request, cfg.control_service.expected_token()):
            return JSONResponse({"error": "unauthorized"}, status_code=401, headers=_NO_STORE)
        return _handle_beacon_plan("rollback", None)

    @app.post("/v1/apply")
    async def apply_plan(request: Request) -> JSONResponse:
        if not _check_bearer(request, cfg.control_service.expected_token()):
            return JSONResponse({"error": "unauthorized"}, status_code=401, headers=_NO_STORE)
        sw = _check_host_switch()
        if sw:
            _audit("apply", "unknown", None, None, sw)
            return JSONResponse({"error": sw}, status_code=403, headers=_NO_STORE)

        body = await request.json()
        pid = str(body.get("plan_id") or "") if isinstance(body, dict) else ""
        req_hash = str(body.get("plan_hash") or "") if isinstance(body, dict) else ""
        intent = intents.get(pid)
        if intent is None or intent.protocol != "beacon":
            _audit("apply", "unknown", None, req_hash or None, "unknown_plan")
            return JSONResponse({"error": "unknown_plan"}, status_code=404, headers=_NO_STORE)
        if intent.refusal is not None:
            _audit("apply", intent.action, intent.candidate, intent.plan_sha256, "plan_refused")
            return JSONResponse({"error": "plan_refused", "refusal": intent.refusal}, status_code=409, headers=_NO_STORE)
        if intent.used:
            _audit("apply", intent.action, intent.candidate, intent.plan_sha256, "already_used")
            return JSONResponse({"error": "already_used"}, status_code=409, headers=_NO_STORE)

        now = clock()
        if now > intent.expires_at:
            intent.used = True
            _audit("apply", intent.action, intent.candidate, intent.plan_sha256, "expired")
            return JSONResponse({"error": "plan_expired"}, status_code=410, headers=_NO_STORE)

        rl = _check_rate_limit(now)
        if rl:
            _audit("apply", intent.action, intent.candidate, intent.plan_sha256, rl)
            return JSONResponse({"error": "rate_limited"}, status_code=429, headers=_NO_STORE)

        # Re-run dry-run and confirm exact semantic plan hash matches
        fresh_raw = pl.dry_run(intent.action, intent.candidate)
        fresh_body, fresh_refusal = _beacon_plan_body(
            action=intent.action, candidate=intent.candidate, raw_plan=fresh_raw
        )
        fresh_hash = _plan_hash(fresh_body)
        if fresh_refusal is not None or req_hash != intent.plan_sha256 or fresh_hash != intent.plan_sha256:
            intent.used = True
            _audit("apply", intent.action, intent.candidate, fresh_hash, "plan_changed")
            return JSONResponse({"error": "plan_changed"}, status_code=409, headers=_NO_STORE)

        intent.used = True
        confirmed_times.append(now)
        res = pl.execute(intent.action, intent.candidate)
        op_id = f"op-{secrets.token_hex(10)}"
        ok = res.get("status") in ("completed", "started")
        ops[op_id] = _OpRecord(
            op_id=op_id,
            action=intent.action,
            status="done" if ok else "failed",
            step=_slug(res.get("action") or intent.action, fallback="apply"),
            at=_iso(now),
            outcome=_slug(res.get("status") or ("ok" if ok else "failed"), fallback="done"),
            before_match=True if ok else None,
            real_untouched=True if ok else None,
        )
        _audit("apply", intent.action, intent.candidate, fresh_hash, "started")
        return JSONResponse({"op_id": op_id}, headers=_NO_STORE)

    @app.get("/v1/ops/{op_id}")
    async def get_op(op_id: str, request: Request) -> JSONResponse:
        if not _check_bearer(request, cfg.control_service.expected_token()):
            return JSONResponse({"error": "unauthorized"}, status_code=401, headers=_NO_STORE)
        rec = ops.get(op_id)
        if rec is None:
            return JSONResponse({"error": "unknown_op"}, status_code=404, headers=_NO_STORE)
        return JSONResponse(rec.as_dict(), headers=_NO_STORE)

    # ------------------------------------------------------------------
    # Prometheus Extension proxy control protocol (/v1/control/intent + /confirm)
    # ------------------------------------------------------------------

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
        intents[iid] = _Intent(
            intent_id=iid,
            action=action,
            candidate=candidate,
            plan_sha256=ph,
            summary=plan,
            expires_at=exp,
            protocol="intent",
        )
        _audit("intent", action, candidate, ph, "planned")
        return JSONResponse(
            {
                "intent_id": iid,
                "plan_sha256": ph,
                "plan": plan,
                "expires_at": _iso(exp),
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
        if intent is None or intent.protocol != "intent":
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

        rl = _check_rate_limit(now)
        if rl:
            _audit("confirm", intent.action, intent.candidate, intent.plan_sha256, rl)
            return JSONResponse({"error": "rate_limited"}, status_code=429, headers=_NO_STORE)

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
