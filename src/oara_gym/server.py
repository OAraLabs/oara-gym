"""Read-only OAra Gym status & manifest service (Prometheus Extension contract).

Endpoints:
  GET /health                -> liveness
  GET /integration/manifest  -> declarative capabilities for Prometheus / Beacon
  GET /v1/status             -> counts-only training & pipeline status (never trace text)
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


def _read_last_jsonl(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    last: str | None = None
    try:
        with path.open("r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if s:
                    last = s
        if not last:
            return None
        obj = json.loads(last)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _grad_health(grad_norm: Any) -> str | None:
    if not isinstance(grad_norm, (int, float)):
        return None
    if grad_norm < 8.0:
        return "ok"
    if grad_norm < 15.0:
        return "warn"
    return "high"


def _extract_health(run_dir: Path, val_history: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Extract counts/metrics-only training health signals (never trace text)."""
    last_row = _read_last_jsonl(run_dir / "train-log.jsonl")
    latest_val = val_history[-1] if val_history else None
    if not last_row and not latest_val:
        return None
    health: dict[str, Any] = {}
    if last_row:
        for key in ("grad_norm", "loss", "dpo_loss", "reward_chosen", "reward_rejected", "margin", "acc", "peak_mem_gb"):
            if key in last_row and isinstance(last_row[key], (int, float)):
                health[key] = last_row[key]
        gh = _grad_health(last_row.get("grad_norm"))
        if gh is not None:
            health["grad_health"] = gh
    if latest_val:
        if isinstance(latest_val.get("val_loss"), (int, float)):
            health["latest_val_loss"] = latest_val["val_loss"]
        if isinstance(latest_val.get("val_acc"), (int, float)):
            health["latest_val_acc"] = latest_val["val_acc"]
    return health or None


def _active_champion(models_dir: Path | None) -> str | None:
    if models_dir is None:
        return None
    active = models_dir / "active.gguf"
    if not active.exists() and not active.is_symlink():
        return None
    try:
        return active.resolve().name
    except OSError:
        return None


def snapshot_runs(runs_dir: Path, *, models_dir: Path | None = None) -> dict[str, Any]:
    """Build a strictly counts/enums-only snapshot of runs in *runs_dir*."""
    if not runs_dir.is_dir():
        out: dict[str, Any] = {"active_run": None, "runs": [], "count": 0}
        if models_dir is not None:
            out["champion"] = _active_champion(models_dir)
        return out

    runs: list[dict[str, Any]] = []
    for d in sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        rs = _read_json(d / "run_state.json") or {}
        man = _read_json(d / "manifest.json") or {}
        ps = _read_json(d / "pipeline_state.json") or {}
        prog = rs.get("progress") or {}
        loss_pts = 0
        metrics_f = d / "logs" / "metrics.jsonl"
        if metrics_f.is_file():
            loss_pts = sum(1 for ln in metrics_f.open("r", encoding="utf-8") if ln.strip())

        val_history = rs.get("val_history") or []
        stages_compact = [
            {
                "name": st.get("name"),
                "status": st.get("status"),
                "started_at": st.get("started_at"),
                "finished_at": st.get("finished_at"),
            }
            for st in (ps.get("stages") or [])
            if isinstance(st, dict) and st.get("name")
        ]

        status = (
            ps.get("status")
            if ps.get("status") in ("running", "failed")
            else (man.get("status") or ps.get("status") or ("running" if prog.get("step") else "unknown"))
        )
        updated_at = ps.get("updated_at") or prog.get("updated_at") or rs.get("updated_at")

        runs.append({
            "run": d.name,
            "status": status,
            "stage": ps.get("active_stage") or ("done" if status == "done" else None),
            "stages": stages_compact,
            "trainer": man.get("trainer"),
            "step": prog.get("step"),
            "total_steps": (rs.get("schedule") or {}).get("total_steps") or prog.get("total_steps"),
            "epoch": prog.get("epoch"),
            "epochs": prog.get("epochs"),
            "eta_at": prog.get("eta_at"),
            "updated_at": updated_at,
            "val_history": val_history,
            "loss_points": loss_pts,
            "health": _extract_health(d, val_history),
        })

    active = next((r for r in runs if r.get("status") == "running"), runs[0] if runs else None)
    out = {"active_run": active, "runs": runs[:20], "count": len(runs)}
    if models_dir is not None:
        out["champion"] = _active_champion(models_dir)
    return out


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
        snap = snapshot_runs(cfg.runs_dir, models_dir=cfg.models_dir)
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
