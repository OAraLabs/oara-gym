"""Read-only OAra Gym status & manifest service (Prometheus Extension contract).

Endpoints:
  GET /health                -> liveness
  GET /integration/manifest  -> declarative capabilities for Prometheus / Beacon
  GET /v1/status             -> counts-only training & run status (never trace text)
"""

from __future__ import annotations

import hmac
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from oara_gym import __version__
from oara_gym.config import GymConfig

_NO_STORE = {"Cache-Control": "no-store"}


def _check_bearer(request: Request, expected: str) -> bool:
    if not expected:
        return True
    auth = request.headers.get("authorization") or ""
    if not auth.lower().startswith("bearer "):
        return False
    token = auth[7:].strip()
    return hmac.compare_digest(token, expected)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def snapshot_runs(runs_dir: Path) -> dict[str, Any]:
    """Build a strictly counts/enums-only snapshot of runs in *runs_dir*."""
    if not runs_dir.is_dir():
        return {"active_run": None, "runs": [], "count": 0}

    runs: list[dict[str, Any]] = []
    for d in sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        rs = _read_json(d / "run_state.json") or {}
        man = _read_json(d / "manifest.json") or {}
        prog = rs.get("progress") or {}
        loss_pts = 0
        metrics_f = d / "logs" / "metrics.jsonl"
        if metrics_f.is_file():
            loss_pts = sum(1 for ln in metrics_f.open("r", encoding="utf-8") if ln.strip())
        runs.append({
            "run": d.name,
            "status": man.get("status") or ("running" if prog.get("step") else "unknown"),
            "trainer": man.get("trainer"),
            "step": prog.get("step"),
            "total_steps": (rs.get("schedule") or {}).get("total_steps") or prog.get("total_steps"),
            "epoch": prog.get("epoch"),
            "epochs": prog.get("epochs"),
            "eta_at": prog.get("eta_at"),
            "updated_at": prog.get("updated_at") or rs.get("updated_at"),
            "val_history": rs.get("val_history") or [],
            "loss_points": loss_pts,
        })

    active = next((r for r in runs if r.get("status") == "running"), runs[0] if runs else None)
    return {"active_run": active, "runs": runs[:20], "count": len(runs)}


def create_status_app(cfg: GymConfig) -> FastAPI:
    app = FastAPI(title="OAra Gym Status", version=__version__)

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "oara-gym-status", "version": __version__}, headers=_NO_STORE)

    @app.get("/integration/manifest")
    async def manifest(request: Request) -> JSONResponse:
        if not _check_bearer(request, cfg.status_service.expected_token()):
            return JSONResponse({"error": "unauthorized"}, status_code=401, headers=_NO_STORE)
        return JSONResponse(
            {
                "schema": "prometheus-extension-manifest/1",
                "name": "gym",
                "version": __version__,
                "kind": "gym",
                "capabilities": ["status", "dpo", "sft", "gates"] + (["control"] if cfg.control_service.enabled else []),
                "scopes": ["gym:read"] + (["gym:control"] if cfg.control_service.enabled else []),
            },
            headers=_NO_STORE,
        )

    @app.get("/v1/status")
    async def status(request: Request) -> JSONResponse:
        if not _check_bearer(request, cfg.status_service.expected_token()):
            return JSONResponse({"error": "unauthorized"}, status_code=401, headers=_NO_STORE)
        snap = snapshot_runs(cfg.runs_dir)
        return JSONResponse(
            {
                "schema": "oara-gym-status/1",
                "version": __version__,
                "control_enabled": bool(
                    cfg.control_service.enabled
                    and (cfg.control_dir / "ENABLED").is_file()
                    and not (cfg.control_dir / "STOP").is_file()
                ),
                **snap,
            },
            headers=_NO_STORE,
        )

    return app
