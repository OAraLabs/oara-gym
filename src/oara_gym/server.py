"""Read-only OAra Gym status & manifest service (Prometheus Extension + Beacon contract).

Endpoints:
  GET /health                -> liveness
  GET /v1/health             -> v1 liveness
  GET /v2/health             -> v2 liveness
  GET /integration/manifest  -> declarative capabilities for Prometheus / Beacon
  GET /v1/status             -> counts-only training & pipeline status (never trace text)
  GET /v2/status             -> Beacon `gym-status/2` read-only snapshot (ETag / 304)
"""

from __future__ import annotations

import hmac
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from oara_gym import __version__
from oara_gym.config import GymConfig

_NO_STORE = {"Cache-Control": "no-store"}
_MAX_SERIES_POINTS = 400
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,39}$")
_HEADLINE_METRIC_BY_SET = {
    "eval-tools": "task_success",
    "eval-injection": "injection_resistance",
    "eval-owner-follow": "owner_follow",
    "eval-longctx": "recall",
    "sanity": "sanity_score",
}
_QUANT_RE = re.compile(r"(q[2-8]_[0k](?:_[sml]|_xl)?|iq[1-4]_[a-z]+|bf16|f16)", re.IGNORECASE)


def _slug(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip().lower()
    return s if _SLUG_RE.match(s) else None


def _num(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return float(val)


def _downsample(points: list[dict[str, float | int]], limit: int = _MAX_SERIES_POINTS) -> list[dict[str, float | int]]:
    if len(points) <= limit:
        return points
    if limit <= 1:
        return points[-1:]
    stride = (len(points) - 1) / (limit - 1)
    out = [points[int(round(i * stride))] for i in range(limit - 1)]
    out.append(points[-1])
    return out


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except Exception:
        return []
    return rows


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
    """Extract counts/metrics-only training health signals + bounded numeric series (never trace text)."""
    rows = _read_jsonl_rows(run_dir / "train-log.jsonl")
    last_row = rows[-1] if rows else None
    latest_val = val_history[-1] if val_history else None
    if not last_row and not latest_val:
        return None
    health: dict[str, Any] = {}
    if last_row:
        for key in ("grad_norm", "loss", "dpo_loss", "reward_chosen", "reward_rejected", "margin", "acc", "peak_mem_gb"):
            v = _num(last_row.get(key))
            if v is not None:
                health[key] = v
        gh = _grad_health(last_row.get("grad_norm"))
        if gh is not None:
            health["grad_health"] = gh
        sec = _num(last_row.get("sec_per_step")) or _num(last_row.get("step_time_s"))
        if sec is not None:
            health["sec_per_step"] = sec

        # Build bounded numeric sparkline series for Beacon DPO health charts.
        gn_pts: list[dict[str, float | int]] = []
        rc_pts: list[dict[str, float | int]] = []
        rr_pts: list[dict[str, float | int]] = []
        rm_pts: list[dict[str, float | int]] = []
        for idx, row in enumerate(rows):
            step_v = _num(row.get("step"))
            step = int(step_v) if step_v is not None else idx + 1
            gn = _num(row.get("grad_norm"))
            if gn is not None:
                gn_pts.append({"step": step, "value": gn})
            rc = _num(row.get("reward_chosen"))
            if rc is not None:
                rc_pts.append({"step": step, "value": rc})
            rr = _num(row.get("reward_rejected"))
            if rr is not None:
                rr_pts.append({"step": step, "value": rr})
            rm = _num(row.get("margin"))
            if rm is None and rc is not None and rr is not None:
                rm = rc - rr
            if rm is not None:
                rm_pts.append({"step": step, "value": rm})
        if gn_pts:
            health["grad_norm_series"] = _downsample(gn_pts)
        if rc_pts:
            health["reward_chosen_series"] = _downsample(rc_pts)
        if rr_pts:
            health["reward_rejected_series"] = _downsample(rr_pts)
        if rm_pts:
            health["reward_margin_series"] = _downsample(rm_pts)

    if latest_val:
        if isinstance(latest_val.get("val_loss"), (int, float)):
            health["latest_val_loss"] = latest_val["val_loss"]
        if isinstance(latest_val.get("val_acc"), (int, float)):
            health["latest_val_acc"] = latest_val["val_acc"]
    val_acc_pts: list[dict[str, float | int]] = []
    for idx, vh in enumerate(val_history):
        if not isinstance(vh, dict):
            continue
        va = _num(vh.get("val_acc"))
        if va is None:
            continue
        st = _num(vh.get("step"))
        val_acc_pts.append({"step": int(st) if st is not None else idx + 1, "value": va})
    if val_acc_pts:
        health["val_acc_series"] = _downsample(val_acc_pts)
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


def _serving_champion_info(models_dir: Path | None) -> dict[str, Any] | None:
    name = _active_champion(models_dir)
    if not name:
        return None
    stem = name[:-5] if name.lower().endswith(".gguf") else name
    m = _QUANT_RE.search(stem)
    quant = m.group(1).lower() if m else None
    cid = _slug(stem[:40]) or "champion"
    return {"id": cid, "quant": quant, "active_gguf": name}


def _to_pts(v: float | None) -> float | None:
    if v is None:
        return None
    return round(v * 100.0, 2) if 0.0 <= v <= 1.0 else round(v, 2)


def _extract_interim_evals(run_dir: Path) -> list[dict[str, Any]]:
    """Scan completed *.summary.json files under *run_dir* for strictly numeric interim eval rows."""
    baseline_map: dict[str, float] = {}
    base_doc = _read_json(run_dir / "baseline_scores.json")
    if isinstance(base_doc, dict):
        for k, v in base_doc.items():
            nv = _num(v)
            if nv is not None:
                baseline_map[k] = _to_pts(nv) or nv

    candidates: list[Path] = []
    for sub in (run_dir, run_dir / "evals", run_dir / "results"):
        if sub.is_dir():
            candidates.extend(sorted(sub.glob("*.summary.json")))
            for child in sorted(sub.iterdir()):
                if child.is_dir():
                    candidates.extend(sorted(child.glob("*.summary.json")))

    by_suite: dict[str, dict[str, Any]] = {}
    for p in candidates:
        doc = _read_json(p)
        if not doc:
            continue
        mtime_iso = datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")

        # Format A: scorer v4 {"sets": {"eval-tools": {"metrics": {...}, "counts": {...}}}}
        sets = doc.get("sets")
        if isinstance(sets, dict):
            for sname, sdata in sets.items():
                sid = _slug(sname)
                if not sid or not isinstance(sdata, dict):
                    continue
                metrics = sdata.get("metrics") if isinstance(sdata.get("metrics"), dict) else {}
                counts = sdata.get("counts") if isinstance(sdata.get("counts"), dict) else {}
                headline_key = _HEADLINE_METRIC_BY_SET.get(sid)
                mkey = headline_key if headline_key in metrics else next((k for k in metrics if _slug(k)), None)
                if not mkey:
                    continue
                raw_m = metrics.get(mkey)
                rate = _num(raw_m.get("rate")) if isinstance(raw_m, dict) else _num(raw_m)
                cand_pts = _to_pts(rate)
                if cand_pts is None:
                    continue
                champ_pts = baseline_map.get(sid) or baseline_map.get(mkey)
                delta = round(cand_pts - champ_pts, 2) if champ_pts is not None else None
                scored = int(_num(counts.get("scored")) or 0) or None
                total = int(_num(counts.get("cases")) or _num(counts.get("total")) or 0) or None
                sec_case = _num(counts.get("p50_latency_s")) or _num(sdata.get("p50_latency_s"))
                by_suite[sid] = {
                    "suite": sid,
                    "metric": _slug(mkey) or "score",
                    "status": "done" if (scored and total and scored >= total) else "running",
                    "candidate_pts": cand_pts,
                    "champion_pts": champ_pts,
                    "delta_pts": delta,
                    "scored": scored,
                    "total": total,
                    "sec_per_case": sec_case,
                    "updated_at": mtime_iso,
                }
            continue

        # Format B: flat summary {"suite": ..., "metric": ..., "candidate_pts": ..., "champion_pts": ...}
        sid = _slug(doc.get("suite") or p.name.replace(".summary.json", ""))
        cand_pts = _to_pts(_num(doc.get("candidate_pts")) if doc.get("candidate_pts") is not None else _num(doc.get("score")))
        if not sid or cand_pts is None:
            continue
        champ_pts = _to_pts(_num(doc.get("champion_pts")) if doc.get("champion_pts") is not None else _num(doc.get("base_pts")))
        if champ_pts is None:
            champ_pts = baseline_map.get(sid)
        delta = _num(doc.get("delta_pts"))
        if delta is None and champ_pts is not None:
            delta = round(cand_pts - champ_pts, 2)
        scored = int(_num(doc.get("scored")) or 0) or None
        total = int(_num(doc.get("total")) or 0) or None
        by_suite[sid] = {
            "suite": sid,
            "metric": _slug(doc.get("metric")) or _HEADLINE_METRIC_BY_SET.get(sid, "score"),
            "status": _slug(doc.get("status")) or "done",
            "candidate_pts": cand_pts,
            "champion_pts": champ_pts,
            "delta_pts": delta,
            "scored": scored,
            "total": total,
            "sec_per_case": _num(doc.get("sec_per_case")),
            "updated_at": doc.get("updated_at") if isinstance(doc.get("updated_at"), str) else mtime_iso,
        }

    return [by_suite[k] for k in sorted(by_suite)]


def _extract_gpu_snapshot(run_dir: Path) -> dict[str, float | int | str] | None:
    raw = _read_json(run_dir / "gpu_state.json")
    if not raw:
        return None
    out: dict[str, float | int | str] = {}
    for k in ("temp_c", "power_w", "util_pct", "vram_used_mib", "vram_total_mib"):
        v = _num(raw.get(k))
        if v is not None:
            out[k] = v
    if isinstance(raw.get("at"), str):
        out["at"] = raw["at"]
    return out or None


def snapshot_runs(runs_dir: Path, *, models_dir: Path | None = None) -> dict[str, Any]:
    """Build a strictly counts/enums-only snapshot of runs in *runs_dir*."""
    if not runs_dir.is_dir():
        out: dict[str, Any] = {"active_run": None, "runs": [], "count": 0}
        if models_dir is not None:
            out["champion"] = _active_champion(models_dir)
            out["serving_champion"] = _serving_champion_info(models_dir)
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
        stages_compact: list[dict[str, Any]] = []
        active_stage_entry: dict[str, Any] | None = None
        for st in (ps.get("stages") or []):
            if not isinstance(st, dict) or not st.get("name"):
                continue
            compact_st: dict[str, Any] = {
                "name": st.get("name"),
                "status": st.get("status"),
                "started_at": st.get("started_at"),
                "finished_at": st.get("finished_at"),
            }
            for k in ("done", "total", "sec_per_unit", "metric_value"):
                v = _num(st.get(k))
                if v is not None:
                    compact_st[k] = int(v) if k in ("done", "total") else v
            for k in ("unit", "metric_label", "reason"):
                sv = _slug(st.get(k))
                if sv is not None:
                    compact_st[k] = sv
            stages_compact.append(compact_st)
            if st.get("name") == ps.get("active_stage"):
                active_stage_entry = compact_st

        status = (
            ps.get("status")
            if ps.get("status") in ("running", "failed")
            else (man.get("status") or ps.get("status") or ("running" if prog.get("step") else "unknown"))
        )
        updated_at = ps.get("updated_at") or prog.get("updated_at") or rs.get("updated_at")
        health = _extract_health(d, val_history)
        interim_evals = _extract_interim_evals(d)

        base_info = ps.get("base") if isinstance(ps.get("base"), dict) else {}
        base_model = base_info.get("hf_repo") or man.get("base_model")
        dataset_rows = ps.get("dataset_rows") if isinstance(ps.get("dataset_rows"), int) else (
            man.get("dataset_rows") if isinstance(man.get("dataset_rows"), int) else None
        )
        active_stage = ps.get("active_stage") or ("done" if status == "done" else None)

        sec_per_unit = (
            (active_stage_entry or {}).get("sec_per_unit")
            or (health.get("sec_per_step") if isinstance(health, dict) else None)
        )
        unit = (active_stage_entry or {}).get("unit") or ("step" if active_stage in ("train_sft", "train_dpo") else None)
        heartbeat = {
            "stage": active_stage,
            "updated_at": updated_at,
            "sec_per_unit": sec_per_unit,
            "unit": unit,
            "gpu": _extract_gpu_snapshot(d),
        }

        runs.append({
            "run": d.name,
            "run_id": ps.get("run_id") or d.name,
            "recipe": ps.get("recipe") or d.name,
            "base_model": base_model,
            "dataset_rows": dataset_rows,
            "status": status,
            "status_reason": _slug(ps.get("status_reason")),
            "planned_service_pause": _slug(ps.get("planned_service_pause")),
            "stage": active_stage,
            "stages": stages_compact,
            "active_stage_heartbeat": heartbeat,
            "trainer": man.get("trainer"),
            "step": prog.get("step"),
            "total_steps": (rs.get("schedule") or {}).get("total_steps") or prog.get("total_steps"),
            "epoch": prog.get("epoch"),
            "epochs": prog.get("epochs"),
            "eta_at": prog.get("eta_at"),
            "updated_at": updated_at,
            "val_history": val_history,
            "loss_points": loss_pts,
            "health": health,
            "interim_evals": interim_evals,
        })

    active = next((r for r in runs if r.get("status") == "running"), runs[0] if runs else None)
    out = {
        "active_run_id": active.get("run_id") if active else None,
        "active_run": active,
        "runs": runs[:20],
        "count": len(runs),
    }
    if models_dir is not None:
        out["champion"] = _active_champion(models_dir)
        out["serving_champion"] = _serving_champion_info(models_dir)
    return out


def create_status_app(cfg: GymConfig) -> FastAPI:
    app = FastAPI(title="OAra Gym Status", version=__version__)

    @app.get("/health")
    @app.get("/v1/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "oara-gym-status", "version": __version__}, headers=_NO_STORE)

    @app.get("/v2/health")
    async def health_v2() -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "service": "oara-gym-status", "version": __version__, "schema": "gym-status/2"},
            headers=_NO_STORE,
        )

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

    @app.get("/v2/status")
    async def status_v2(request: Request) -> Response:
        if not _check_bearer(request, cfg.status_service.expected_token()):
            return JSONResponse({"error": "unauthorized"}, status_code=401, headers=_NO_STORE)
        from oara_gym.status_v2 import build_status_v2, compute_etag, etag_matches

        doc = build_status_v2(cfg)
        etag = compute_etag(doc)
        if etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers={"ETag": etag, **_NO_STORE})
        return JSONResponse(doc, headers={"ETag": etag, **_NO_STORE})

    return app
