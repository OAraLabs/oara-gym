"""Read-only `gym-status/2` document builder for OAra Beacon (desktop & iOS).

Produces a strictly sanitized JSON document matching the `gym-status/2` contract:
- Every identifier string matches ``^[a-z0-9][a-z0-9_.:-]{0,39}$``.
- Free text, prompts, traces, file paths, real hostnames, and IPs are never emitted.
- Every timestamp is ISO-8601 with clock and timezone offset (accepted by both
  Beacon desktop's `Date.parse` and Beacon iOS's `ISO8601DateFormatter`).
- Hosts are keyed strictly by generic role identifiers (`train_host`, `serve_host`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oara_gym import __version__
from oara_gym.config import GymConfig
from oara_gym.server import (
    _downsample,
    _extract_gpu_snapshot,
    _num,
    _read_json,
    _read_jsonl_rows,
    _serving_champion_info,
    _slug,
    snapshot_runs,
)

SCHEMA_ID_V2 = "gym-status/2"
_GENERIC_HOSTS = ("train_host", "serve_host")
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ROUND_NUM_RE = re.compile(r"(?:^|[-_])r(\d+)(?:$|[-_])", re.IGNORECASE)
_POST_TRAIN_STAGES = ("quantize", "eval", "judge", "gate", "promote")
_TRAIN_STAGES = ("train_sft", "train_dpo", "train")
_VALID_TRAIN_STATUSES = {"not_started", "running", "paused", "done", "failed", "stopped"}
_VALID_PT_STATUSES = {"waiting", "running", "done", "failed", "stopped", "not_started"}
_VALID_SERVICE_STATES = {"up", "degraded", "down", "unknown"}
_VALID_SEVERITIES = {"info", "warn", "critical"}
_VALID_CRITERION_STATUSES = {"pass", "fail", "underpowered", "info"}
_VALID_BAR_KINDS = {"min_delta_pts", "max_drop_pts", "non_inferior_paired", "min_value_pts"}
_MAX_SERIES = 400
_MAX_GPU_HISTORY = 600


def _finite_num(val: Any) -> float | None:
    n = _num(val)
    if n is None or not math.isfinite(n):
        return None
    return n


def _int_num(val: Any) -> int | None:
    n = _finite_num(val)
    if n is None or abs(n) >= 9e15:
        return None
    return int(round(n))


def _bool_val(val: Any) -> bool | None:
    return val if isinstance(val, bool) else None


def _model_slug(val: Any) -> str | None:
    """Turn a HuggingFace-style repo id (no spaces) into a safe `gym-status/2` slug."""
    if not isinstance(val, str):
        return None
    raw = val.strip()
    if not raw or any(ch.isspace() for ch in raw) or ".." in raw:
        return None
    tail = raw.rsplit("/", 1)[-1]
    return _slug(tail[:40])


def _iso_tz(val: Any) -> str | None:
    """Normalize an ISO-8601 timestamp string to clock+offset form (<= 40 chars)."""
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s or len(s) > 40 or "T" not in s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    iso = dt.isoformat(timespec="seconds")
    if iso.endswith("+00:00"):
        iso = iso[:-6] + "Z"
    return iso if len(iso) <= 40 else None


def _day_str(val: Any) -> str | None:
    if not isinstance(val, str) or not _DAY_RE.match(val.strip()):
        return None
    s = val.strip()
    try:
        datetime.strptime(s, "%Y-%m-%d")
    except ValueError:
        return None
    return s


def _mtime_iso(path: Path) -> str | None:
    try:
        ts = path.stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _age_seconds(iso_ts: str | None, now: datetime) -> float | None:
    if not iso_ts:
        return None
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return round(max(0.0, (now - dt).total_seconds()), 1)


def _slug_counts(mapping: Any, limit: int = 200) -> dict[str, float | int]:
    if not isinstance(mapping, dict):
        return {}
    out: dict[str, float | int] = {}
    for k, v in list(mapping.items())[:5000]:
        sk = _slug(k)
        nv = _finite_num(v)
        if sk is not None and nv is not None:
            out[sk] = int(nv) if nv.is_integer() else nv
            if len(out) >= limit:
                break
    return out


def _map_round_phase(active_stage: str | None, status: str | None, stages: list[dict[str, Any]]) -> str:
    st = (status or "").lower()
    stage = (active_stage or "").lower()
    if stage == "harvest":
        return "data"
    if stage in ("prepare_data", "build"):
        return "building"
    if stage in _TRAIN_STAGES:
        return "training"
    if stage in ("quantize", "eval", "judge"):
        return "post_train"
    if stage == "gate":
        return "gating"
    if stage == "promote":
        return "decided" if st == "done" else "gating"
    if st == "done":
        return "decided"
    if st == "failed":
        # Reflect which phase failed if any stage is marked failed.
        failed = next((s.get("name") for s in stages if s.get("status") == "failed"), None)
        if failed in _POST_TRAIN_STAGES:
            return "post_train"
        if failed in _TRAIN_STAGES:
            return "training"
        return "decided"
    if st == "running":
        return "training"
    return "idle"


def _extract_train_loss(run_dir: Path) -> list[dict[str, float | int]]:
    rows = _read_jsonl_rows(run_dir / "train-log.jsonl")
    if not rows:
        rows = _read_jsonl_rows(run_dir / "logs" / "metrics.jsonl")
    pts: list[dict[str, float | int]] = []
    for idx, row in enumerate(rows):
        loss = _finite_num(row.get("loss"))
        if loss is None:
            loss = _finite_num(row.get("dpo_loss"))
        if loss is None:
            loss = _finite_num(row.get("train_loss"))
        if loss is None:
            continue
        step = _int_num(row.get("step"))
        pts.append({"step": step if step is not None else idx + 1, "loss": loss})
    return _downsample(pts, _MAX_SERIES)


def _extract_loss_history(items: Any, value_keys: tuple[str, ...]) -> list[dict[str, float | int]]:
    if not isinstance(items, list):
        return []
    pts: list[dict[str, float | int]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        loss = None
        for k in value_keys:
            loss = _finite_num(item.get(k))
            if loss is not None:
                break
        if loss is None:
            continue
        step = _int_num(item.get("step"))
        pts.append({"step": step if step is not None else idx + 1, "loss": loss})
    return _downsample(pts, _MAX_SERIES)


def _extract_checkpoints(run_dir: Path, run_state: dict[str, Any]) -> list[dict[str, Any]]:
    raw = run_state.get("checkpoints")
    out: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw[:1000]:
            if isinstance(item, int) and not isinstance(item, bool):
                out.append({"step": item, "at": None})
            elif isinstance(item, dict):
                step = _int_num(item.get("step"))
                if step is not None:
                    out.append({"step": step, "at": _iso_tz(item.get("at"))})
    if not out:
        ckpts_dir = run_dir / "checkpoints"
        if ckpts_dir.is_dir():
            for child in sorted(ckpts_dir.iterdir()):
                m = re.search(r"(\d+)$", child.name)
                if m:
                    out.append({"step": int(m.group(1)), "at": _mtime_iso(child)})
    return out[:1000]


def _sanitize_scorecards(raw_list: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_list, list):
        return []
    out: list[dict[str, Any]] = []
    for raw in raw_list[:2000]:
        if not isinstance(raw, dict):
            continue
        rnd = _slug(raw.get("round"))
        cand = _slug(raw.get("candidate"))
        if not rnd or not cand:
            continue
        criteria: list[dict[str, Any]] = []
        for rk in (raw.get("criteria") or [])[:30]:
            if not isinstance(rk, dict):
                continue
            cid = _slug(rk.get("id"))
            if not cid:
                continue
            status = rk.get("status") if rk.get("status") in _VALID_CRITERION_STATUSES else "info"
            raw_bar = rk.get("bar") if isinstance(rk.get("bar"), dict) else {}
            bar_kind = raw_bar.get("kind") if raw_bar.get("kind") in _VALID_BAR_KINDS else "min_delta_pts"
            criteria.append({
                "id": cid,
                "status": status,
                "bar": {"kind": bar_kind, "pts": _finite_num(raw_bar.get("pts"))},
                "base_pts": _finite_num(rk.get("base_pts")),
                "candidate_pts": _finite_num(rk.get("candidate_pts")),
                "delta_pts": _finite_num(rk.get("delta_pts")),
                "ci_low_pts": _finite_num(rk.get("ci_low_pts")),
                "ci_high_pts": _finite_num(rk.get("ci_high_pts")),
                "n": _int_num(rk.get("n")),
            })
        ref_replay: dict[str, dict[str, int | None]] | None = None
        if isinstance(raw.get("reference_replay"), dict):
            rr: dict[str, dict[str, int | None]] = {}
            for sname, svals in list(raw["reference_replay"].items())[:8]:
                ss = _slug(sname)
                if not ss or not isinstance(svals, dict):
                    continue
                rr[ss] = {
                    "fa_pass": _int_num(svals.get("fa_pass")),
                    "fa_n": _int_num(svals.get("fa_n")),
                    "tc_pass": _int_num(svals.get("tc_pass")),
                    "tc_n": _int_num(svals.get("tc_n")),
                }
            if rr:
                ref_replay = rr
        verdict = _slug(raw.get("verdict"))
        out.append({
            "round": rnd,
            "run": _slug(raw.get("run")),
            "candidate": cand,
            "quant": _slug(raw.get("quant")),
            "vs": _slug(raw.get("vs")),
            "verdict": verdict if verdict in ("pass", "fail") else None,
            "outcome": _slug(raw.get("outcome")),
            "created_at": _iso_tz(raw.get("created_at")),
            "selected": _bool_val(raw.get("selected")),
            "promoted": _bool_val(raw.get("promoted")),
            "criteria": criteria,
            "reference_replay": ref_replay,
        })
    return out


def _collect_scorecards(cfg: GymConfig) -> list[dict[str, Any]]:
    collected: list[Any] = []
    top = _read_json(cfg.work_dir / "scorecards.json")
    if isinstance(top, dict) and isinstance(top.get("scorecards"), list):
        collected.extend(top["scorecards"])
    if cfg.runs_dir.is_dir():
        for d in sorted(cfg.runs_dir.iterdir()):
            if not d.is_dir():
                continue
            for fname in ("scorecards.json", "scorecard.json", "gate_result.json"):
                doc = _read_json(d / fname)
                if not doc:
                    continue
                if isinstance(doc.get("scorecards"), list):
                    collected.extend(doc["scorecards"])
                elif doc.get("round") and doc.get("candidate"):
                    collected.append(doc)
    return _sanitize_scorecards(collected)


def _sanitize_services(raw_list: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_list, list):
        return []
    out: list[dict[str, Any]] = []
    for raw in raw_list[:20]:
        if not isinstance(raw, dict):
            continue
        sid = _slug(raw.get("id"))
        if not sid:
            continue
        state = raw.get("state") if raw.get("state") in _VALID_SERVICE_STATES else "unknown"
        planned = (state in ("down", "degraded")) and (raw.get("planned") is True)
        out.append({
            "id": sid,
            "state": state,
            "planned": planned,
            "reason": None if state == "up" else _slug(raw.get("reason")),
            "until": _iso_tz(raw.get("until")) if planned else None,
        })
    return out


def _sanitize_gpu_history(path: Path) -> list[dict[str, Any]]:
    rows = _read_jsonl_rows(path)
    out: list[dict[str, Any]] = []
    for row in rows[-_MAX_GPU_HISTORY:]:
        at = _iso_tz(row.get("at"))
        if not at:
            continue
        entry: dict[str, Any] = {"at": at}
        for k in ("temp_c", "power_w", "util_pct"):
            v = _finite_num(row.get(k))
            if v is not None:
                entry[k] = v
        if len(entry) > 1:
            out.append(entry)
    return out


def _sanitize_host(raw: dict[str, Any]) -> dict[str, Any]:
    disk: list[dict[str, Any]] = []
    for d in (raw.get("disk") or [])[:8]:
        if not isinstance(d, dict):
            continue
        mount = _slug(d.get("mount"))
        if mount:
            disk.append({
                "mount": mount,
                "free_gib": _finite_num(d.get("free_gib")),
                "total_gib": _finite_num(d.get("total_gib")),
            })
    gpu_raw = raw.get("gpu") if isinstance(raw.get("gpu"), dict) else None
    gpu = None
    if gpu_raw:
        gpu = {
            "temp_c": _finite_num(gpu_raw.get("temp_c")),
            "power_w": _finite_num(gpu_raw.get("power_w")),
            "power_limit_w": _finite_num(gpu_raw.get("power_limit_w")),
            "util_pct": _finite_num(gpu_raw.get("util_pct")),
            "vram_used_mib": _finite_num(gpu_raw.get("vram_used_mib")),
            "vram_total_mib": _finite_num(gpu_raw.get("vram_total_mib")),
            "at": _iso_tz(gpu_raw.get("at")),
        }
    win_raw = raw.get("window") if isinstance(raw.get("window"), dict) else None
    window = None
    if win_raw:
        window = {
            "open": win_raw.get("open") is True,
            "mode": _slug(win_raw.get("mode")),
            "job": _slug(win_raw.get("job")),
            "opened_at": _iso_tz(win_raw.get("opened_at")),
            "ends_at": _iso_tz(win_raw.get("ends_at")),
            "deadman_at": _iso_tz(win_raw.get("deadman_at")),
            "no_swaps_flag": _bool_val(win_raw.get("no_swaps_flag")),
        }
    biz_raw = raw.get("business") if isinstance(raw.get("business"), dict) else None
    business = None
    if biz_raw:
        business = {
            "state": _slug(biz_raw.get("state")),
            "verified_at": _iso_tz(biz_raw.get("verified_at")),
            "last_restore_at": _iso_tz(biz_raw.get("last_restore_at")),
            "last_restore_ok": _bool_val(biz_raw.get("last_restore_ok")),
        }
    wd_raw = raw.get("watchdog") if isinstance(raw.get("watchdog"), dict) else None
    watchdog = None
    if wd_raw:
        watchdog = {
            "last_check": _iso_tz(wd_raw.get("last_check")),
            "last_ok": _bool_val(wd_raw.get("last_ok")),
            "consecutive_fails": _int_num(wd_raw.get("consecutive_fails")),
        }
    return {
        "reachable": _bool_val(raw.get("reachable")),
        "boot_at": _iso_tz(raw.get("boot_at")),
        "boot_explained": _bool_val(raw.get("boot_explained")),
        "disk": disk,
        "gpu": gpu,
        "gpu_history_24h": [
            {
                "at": _iso_tz(p.get("at")),
                "temp_c": _finite_num(p.get("temp_c")),
                "power_w": _finite_num(p.get("power_w")),
                "util_pct": _finite_num(p.get("util_pct")),
            }
            for p in (raw.get("gpu_history_24h") or [])[:_MAX_GPU_HISTORY]
            if isinstance(p, dict) and _iso_tz(p.get("at"))
        ],
        "failed_units": _int_num(raw.get("failed_units")),
        "gpu_role": _slug(raw.get("gpu_role")),
        "window": window,
        "business": business,
        "watchdog": watchdog,
        "services": _sanitize_services(raw.get("services")),
    }


def _sanitize_last_night(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    windows: list[dict[str, Any]] = []
    for w in (raw.get("windows") or [])[:12]:
        if isinstance(w, dict):
            windows.append({
                "host": _slug(w.get("host")),
                "opened_at": _iso_tz(w.get("opened_at")),
                "closed_at": _iso_tz(w.get("closed_at")),
                "restore_ok": _bool_val(w.get("restore_ok")),
            })
    nwh: list[dict[str, Any]] = []
    for h in (raw.get("night_watch_hosts") or [])[:4]:
        if not isinstance(h, dict):
            continue
        hid = _slug(h.get("host"))
        if not hid:
            continue
        nwh.append({
            "host": hid,
            "result": _slug(h.get("result")) or "unknown",
            "steps": _int_num(h.get("steps")),
            "problems": _int_num(h.get("problems")),
            "checked_at": _iso_tz(h.get("checked_at")),
            "reason": _slug(h.get("reason")),
        })
    t_raw = raw.get("teacher") if isinstance(raw.get("teacher"), dict) else None
    tr_raw = raw.get("training") if isinstance(raw.get("training"), dict) else None
    g_raw = raw.get("gpu_train_host") if isinstance(raw.get("gpu_train_host"), dict) else None
    return {
        "date": _day_str(raw.get("date")),
        "windows": windows,
        "teacher": {
            "tasks": _int_num(t_raw.get("tasks")),
            "kept": _int_num(t_raw.get("kept")),
            "rows": _int_num(t_raw.get("rows")),
        } if t_raw else None,
        "training": {
            "step_from": _int_num(tr_raw.get("step_from")),
            "step_to": _int_num(tr_raw.get("step_to")),
        } if tr_raw else None,
        "gpu_train_host": {
            "max_temp_c": _finite_num(g_raw.get("max_temp_c")),
            "max_power_w": _finite_num(g_raw.get("max_power_w")),
        } if g_raw else None,
        "night_watch": _slug(raw.get("night_watch")) or "unknown",
        "night_watch_hosts": nwh,
        "alerts": _int_num(raw.get("alerts")),
    }


def _sanitize_alerts(raw_list: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_list, list):
        return []
    out: list[dict[str, Any]] = []
    for raw in raw_list[:50]:
        if not isinstance(raw, dict):
            continue
        kind = _slug(raw.get("kind"))
        if not kind:
            continue
        sev = raw.get("severity") if raw.get("severity") in _VALID_SEVERITIES else "warn"
        out.append({
            "kind": kind,
            "host": _slug(raw.get("host")),
            "since": _iso_tz(raw.get("since")),
            "severity": sev,
            "count": _int_num(raw.get("count")),
            "service": _slug(raw.get("service")),
            "reason": _slug(raw.get("reason")),
        })
    return out


def _sanitize_data(raw: dict[str, Any] | None, *, round_id: str | None, recipe: str | None, train_rows: int | None, val_rows: int | None, built_at: str | None) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        pool_raw = raw.get("pool") if isinstance(raw.get("pool"), dict) else None
        ds_raw = raw.get("dataset") if isinstance(raw.get("dataset"), dict) else None
        tasksets: list[dict[str, Any]] = []
        for ts in (raw.get("tasksets") or [])[:500]:
            if not isinstance(ts, dict):
                continue
            name = _slug(ts.get("name"))
            if not name:
                continue
            tasksets.append({
                "name": name,
                "rows": _int_num(ts.get("rows")),
                "held": _bool_val(ts.get("held")),
                "self_bleu4": _finite_num(ts.get("self_bleu4")),
                "self_bleu4_with_earlier": _finite_num(ts.get("self_bleu4_with_earlier")),
                "dup_of_earlier_share": _finite_num(ts.get("dup_of_earlier_share")),
                "seeds_used": _int_num(ts.get("seeds_used")),
                "per_seed_mean": _finite_num(ts.get("per_seed_mean")),
                "per_seed_max": _int_num(ts.get("per_seed_max")),
            })
        pool_history: list[dict[str, Any]] = []
        for ph in (raw.get("pool_history") or [])[:400]:
            if not isinstance(ph, dict):
                continue
            day = _day_str(ph.get("date"))
            if not day:
                continue
            pool_history.append({
                "date": day,
                "added": _int_num(ph.get("added")),
                "added_by_source": _slug_counts(ph.get("added_by_source")),
                "total": _int_num(ph.get("total")),
            })
        history: list[dict[str, Any]] = []
        for h in (raw.get("history") or [])[:500]:
            if not isinstance(h, dict):
                continue
            hr = _slug(h.get("round"))
            if not hr:
                continue
            history.append({
                "round": hr,
                "train_rows": _int_num(h.get("train_rows")),
                "val_rows": _int_num(h.get("val_rows")),
                "tool_call_share": _finite_num(h.get("tool_call_share")),
            })
        parts: list[dict[str, Any]] = []
        if ds_raw:
            for p in (ds_raw.get("parts") or [])[:200]:
                if isinstance(p, dict) and _slug(p.get("name")):
                    parts.append({"name": _slug(p.get("name")), "train_rows": _int_num(p.get("train_rows"))})
        return {
            "pool": {
                "updated_at": _iso_tz(pool_raw.get("updated_at")),
                "rows_total": _int_num(pool_raw.get("rows_total")),
                "max_derived_rows": _int_num(pool_raw.get("max_derived_rows")),
                "rows_by_source": _slug_counts(pool_raw.get("rows_by_source")),
            } if pool_raw else None,
            "tasksets": tasksets,
            "dataset": {
                "name": _slug(ds_raw.get("name")),
                "round": _slug(ds_raw.get("round")),
                "built_at": _iso_tz(ds_raw.get("built_at")),
                "train_rows": _int_num(ds_raw.get("train_rows")),
                "val_rows": _int_num(ds_raw.get("val_rows")),
                "tool_call_share": _finite_num(ds_raw.get("tool_call_share")),
                "tokens_p50": _int_num(ds_raw.get("tokens_p50")),
                "tokens_p90": _int_num(ds_raw.get("tokens_p90")),
                "per_seed_cap": _int_num(ds_raw.get("per_seed_cap")),
                "seeds_over_cap": _int_num(ds_raw.get("seeds_over_cap")),
                "by_source": _slug_counts(ds_raw.get("by_source")),
                "by_area": _slug_counts(ds_raw.get("by_area")),
                "by_category": _slug_counts(ds_raw.get("by_category")),
                "parts": parts,
            } if ds_raw else None,
            "pool_history": pool_history,
            "history": history,
        }
    if train_rows is None and val_rows is None:
        return None
    return {
        "pool": None,
        "tasksets": [],
        "dataset": {
            "name": recipe or round_id,
            "round": round_id,
            "built_at": built_at,
            "train_rows": train_rows,
            "val_rows": val_rows,
            "tool_call_share": None,
            "tokens_p50": None,
            "tokens_p90": None,
            "per_seed_cap": None,
            "seeds_over_cap": None,
            "by_source": {},
            "by_area": {},
            "by_category": {},
            "parts": [],
        },
        "pool_history": [],
        "history": [],
    }


def _build_timeline(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for r in runs[:20]:
        rnd = _slug(r.get("run_id") or r.get("run"))
        for st in (r.get("stages") or []):
            if not isinstance(st, dict):
                continue
            name = st.get("name")
            started = _iso_tz(st.get("started_at"))
            finished = _iso_tz(st.get("finished_at"))
            status = st.get("status")
            if name in _TRAIN_STAGES:
                if started:
                    events.append({"at": started, "kind": "train_started", "host": "train_host", "round": rnd, "value": _finite_num(r.get("total_steps")), "ok": True})
                if finished and status == "done":
                    events.append({"at": finished, "kind": "train_done", "host": "train_host", "round": rnd, "value": _finite_num(r.get("step")), "ok": True})
                elif finished and status == "failed":
                    events.append({"at": finished, "kind": "train_failed", "host": "train_host", "round": rnd, "value": _finite_num(r.get("step")), "ok": False})
            elif name in ("prepare_data", "build") and finished and status == "done":
                events.append({"at": finished, "kind": "build_done", "host": "train_host", "round": rnd, "value": _finite_num(st.get("done")), "ok": True})
            elif name in ("quantize", "eval", "judge"):
                if started and name == "quantize":
                    events.append({"at": started, "kind": "post_train_started", "host": "train_host", "round": rnd, "value": None, "ok": True})
                if finished and status == "done":
                    events.append({"at": finished, "kind": "post_train_step_done", "host": "train_host", "round": rnd, "value": _finite_num(st.get("metric_value")), "ok": True})
            elif name == "gate" and finished and status in ("done", "failed"):
                events.append({"at": finished, "kind": "gate_result", "host": "train_host", "round": rnd, "value": None, "ok": status == "done"})
    events.sort(key=lambda e: e["at"], reverse=True)
    return events[:500]


def build_status_v2(cfg: GymConfig, *, now: datetime | None = None) -> dict[str, Any]:
    """Build a strictly sanitized `gym-status/2` document from *cfg*'s workspace."""
    now_dt = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    generated_at = now_dt.isoformat(timespec="seconds").replace("+00:00", "Z")

    snap = snapshot_runs(cfg.runs_dir, models_dir=cfg.models_dir)
    active = snap.get("active_run")
    runs_list = snap.get("runs") or []

    active_dir: Path | None = None
    if isinstance(active, dict) and isinstance(active.get("run"), str):
        cand_dir = cfg.runs_dir / active["run"]
        if cand_dir.is_dir():
            active_dir = cand_dir

    run_state = _read_json(active_dir / "run_state.json") if active_dir else None
    run_state = run_state or {}
    pipeline_state = _read_json(active_dir / "pipeline_state.json") if active_dir else None
    pipeline_state = pipeline_state or {}
    post_train_file = _read_json(active_dir / "post_train_state.json") if active_dir else None

    # ── serving champion ─────────────────────────────────────────────────────
    serving_champion: dict[str, Any] | None = None
    champ_info = _serving_champion_info(cfg.models_dir)
    if champ_info:
        active_gguf = cfg.models_dir / "active.gguf"
        serving_champion = {
            "id": champ_info["id"],
            "quant": _slug(champ_info.get("quant")),
            "promoted_at": _mtime_iso(active_gguf),
        }

    # ── round, pipeline, training, post_train, interim_evals ─────────────────
    round_obj: dict[str, Any] | None = None
    pipeline_obj: dict[str, Any] | None = None
    training_obj: dict[str, Any] | None = None
    post_train_obj: dict[str, Any] | None = None
    interim_evals: list[dict[str, Any]] = []

    planned_pause: str | None = None
    active_updated_iso: str | None = None
    active_run_slug: str | None = None

    if isinstance(active, dict):
        active_run_slug = _slug(active.get("run_id")) or _slug(active.get("run"))
        recipe_slug = _slug(active.get("recipe"))
        round_slug = _slug(pipeline_state.get("round")) or active_run_slug
        m_rnd = _ROUND_NUM_RE.search(round_slug or "")
        round_num = int(m_rnd.group(1)) if m_rnd else None

        raw_stages = active.get("stages") or []
        active_stage = _slug(active.get("stage"))
        run_status = _slug(active.get("status")) or "unknown"
        planned_pause = _slug(active.get("planned_service_pause"))
        active_updated_iso = _iso_tz(active.get("updated_at"))
        hb = active.get("active_stage_heartbeat") if isinstance(active.get("active_stage_heartbeat"), dict) else {}

        phase = _map_round_phase(active_stage, run_status, raw_stages)
        active_stage_row = next((s for s in raw_stages if isinstance(s, dict) and s.get("name") == active.get("stage")), None)
        phase_since = _iso_tz((active_stage_row or {}).get("started_at")) or active_updated_iso

        decision = _slug(pipeline_state.get("decision"))
        if decision is None:
            if run_status == "failed":
                decision = "fail"
            elif any(s.get("name") == "promote" and s.get("status") == "done" for s in raw_stages if isinstance(s, dict)):
                decision = "promoted"
            elif run_status == "running":
                decision = "pending"

        train_rows = _int_num(active.get("dataset_rows"))
        val_rows = _int_num(pipeline_state.get("val_rows")) or _int_num((run_state.get("dataset") or {}).get("val_rows") if isinstance(run_state.get("dataset"), dict) else None)
        tc_share = _finite_num(pipeline_state.get("tool_call_share"))

        if round_slug:
            round_obj = {
                "id": round_slug,
                "run_id": active_run_slug,
                "number": round_num,
                "base": _model_slug(active.get("base_model")) or "unknown",
                "recipe": recipe_slug,
                "phase": phase,
                "phase_since": phase_since,
                "decision": decision,
                "stop_after": _bool_val(pipeline_state.get("stop_after")),
                "dataset": {
                    "name": recipe_slug or round_slug,
                    "train_rows": train_rows,
                    "val_rows": val_rows,
                    "tool_call_share": tc_share,
                } if (train_rows is not None or val_rows is not None) else None,
                "extract_age_s": _age_seconds(active_updated_iso, now_dt),
            }

        # Unified pipeline stepper object
        stages_v2: list[dict[str, Any]] = []
        for st in raw_stages[:32]:
            if not isinstance(st, dict):
                continue
            sid = _slug(st.get("name"))
            if not sid:
                continue
            stages_v2.append({
                "id": sid,
                "status": _slug(st.get("status")) or "unknown",
                "done": _int_num(st.get("done")),
                "total": _int_num(st.get("total")),
                "unit": _slug(st.get("unit")),
                "sec_per_unit": _finite_num(st.get("sec_per_unit")),
                "metric_label": _slug(st.get("metric_label")),
                "metric_value": _finite_num(st.get("metric_value")),
                "reason": _slug(st.get("reason")),
            })
        if stages_v2 or active_stage or pipeline_state:
            pipeline_obj = {
                "run_id": active_run_slug,
                "active_stage": active_stage,
                "status": run_status,
                "reason": _slug(active.get("status_reason")),
                "updated_at": _iso_tz(hb.get("updated_at")) or active_updated_iso,
                "sec_per_unit": _finite_num(hb.get("sec_per_unit")),
                "unit": _slug(hb.get("unit")),
                "planned_service_pause": planned_pause,
                "stages": stages_v2,
            }

        # Training card + DPO health series
        health = active.get("health") if isinstance(active.get("health"), dict) else {}
        train_stage_row = next(
            (s for s in raw_stages if isinstance(s, dict) and s.get("name") in _TRAIN_STAGES),
            None,
        )
        has_training = bool(
            active.get("step") is not None
            or active.get("total_steps") is not None
            or health
            or active.get("val_history")
            or train_stage_row is not None
        )
        val_loss_series = _extract_loss_history(active.get("val_history"), ("val_loss", "loss"))
        probe_loss_series = _extract_loss_history(run_state.get("probe_history"), ("probe_loss", "loss"))
        train_loss_series = _extract_train_loss(active_dir) if active_dir else []

        if has_training:
            raw_t_status = _slug((train_stage_row or {}).get("status")) or run_status
            if raw_t_status == "pending":
                t_status = "not_started"
            elif raw_t_status in _VALID_TRAIN_STATUSES:
                t_status = raw_t_status
            else:
                t_status = "running" if active.get("step") else "not_started"

            prog = run_state.get("progress") if isinstance(run_state.get("progress"), dict) else {}
            training_obj = {
                "run": active_run_slug,
                "host": "train_host",
                "status": t_status,
                "step": _int_num(active.get("step")),
                "total_steps": _int_num(active.get("total_steps")),
                "epoch": _finite_num(active.get("epoch")),
                "epochs": _int_num(active.get("epochs")),
                "tokens_per_s": _finite_num(prog.get("tokens_per_s")),
                "sec_per_step": _finite_num(health.get("sec_per_step")),
                "eta": _iso_tz(active.get("eta_at")),
                "started_at": _iso_tz((train_stage_row or {}).get("started_at")) or _iso_tz(run_state.get("started_at")),
                "updated_at": _iso_tz(prog.get("updated_at")) or _iso_tz((train_stage_row or {}).get("finished_at")) or active_updated_iso,
                "window_stop_at": _iso_tz(prog.get("window_stop_at")),
                "val_loss": val_loss_series,
                "val_acc": health.get("val_acc_series") or [],
                "probe_loss": probe_loss_series,
                "train_loss": train_loss_series,
                "grad_norm": health.get("grad_norm_series") or [],
                "grad_norm_latest": _finite_num(health.get("grad_norm")),
                "reward_chosen": health.get("reward_chosen_series") or [],
                "reward_rejected": health.get("reward_rejected_series") or [],
                "reward_margin": health.get("reward_margin_series") or [],
                "checkpoints": _extract_checkpoints(active_dir, run_state) if active_dir else [],
            }

        # Interim evals (strictly sanitized, ISO+tz timestamps)
        for ev in (active.get("interim_evals") or [])[:32]:
            if not isinstance(ev, dict):
                continue
            suite = _slug(ev.get("suite"))
            if not suite:
                continue
            interim_evals.append({
                "suite": suite,
                "metric": _slug(ev.get("metric")) or "score",
                "status": _slug(ev.get("status")) or "done",
                "candidate_pts": _finite_num(ev.get("candidate_pts")),
                "champion_pts": _finite_num(ev.get("champion_pts")),
                "delta_pts": _finite_num(ev.get("delta_pts")),
                "scored": _int_num(ev.get("scored")),
                "total": _int_num(ev.get("total")),
                "sec_per_case": _finite_num(ev.get("sec_per_case")),
                "updated_at": _iso_tz(ev.get("updated_at")),
            })

        # Post-train summary (drives Beacon iOS + desktop PostTrainCard)
        pt_stages = [s for s in stages_v2 if s["id"] in _POST_TRAIN_STAGES]
        if isinstance(post_train_file, dict):
            pt_steps = [
                {"id": _slug(s.get("id")), "status": _slug(s.get("status")) or "unknown"}
                for s in (post_train_file.get("steps") or [])[:80]
                if isinstance(s, dict) and _slug(s.get("id"))
            ]
            pt_cands = [
                {
                    "id": _slug(c.get("id")),
                    "step": _int_num(c.get("step")),
                    "val_loss": _finite_num(c.get("val_loss")),
                    "probe_loss": _finite_num(c.get("probe_loss")),
                }
                for c in (post_train_file.get("candidates") or [])[:32]
                if isinstance(c, dict) and _slug(c.get("id"))
            ]
            raw_pts = _slug(post_train_file.get("status")) or "waiting"
            post_train_obj = {
                "run": active_run_slug,
                "status": raw_pts if raw_pts in _VALID_PT_STATUSES else "waiting",
                "outcome": _slug(post_train_file.get("outcome")),
                "started_at": _iso_tz(post_train_file.get("started_at")),
                "finished_at": _iso_tz(post_train_file.get("finished_at")),
                "current_step": _slug(post_train_file.get("current_step")),
                "current_candidate": _slug(post_train_file.get("current_candidate")),
                "updated_at": _iso_tz(post_train_file.get("updated_at")) or active_updated_iso,
                "steps_done": _int_num(post_train_file.get("steps_done")),
                "steps_total": _int_num(post_train_file.get("steps_total")),
                "steps": pt_steps,
                "candidates": pt_cands,
            }
        elif pt_stages:
            pt_done = sum(1 for s in pt_stages if s["status"] in ("done", "skipped"))
            pt_running = next((s for s in pt_stages if s["status"] == "running"), None)
            pt_failed = next((s for s in pt_stages if s["status"] == "failed"), None)
            if pt_failed:
                pt_status = "failed"
            elif pt_running:
                pt_status = "running"
            elif pt_done == len(pt_stages):
                pt_status = "done"
            else:
                pt_status = "waiting"
            running_suite = next((e["suite"] for e in interim_evals if e["status"] == "running"), None)
            current_step = running_suite if (pt_running and pt_running["id"] == "eval" and running_suite) else (pt_running["id"] if pt_running else None)
            latest_val = val_loss_series[-1]["loss"] if val_loss_series else _finite_num(health.get("latest_val_loss"))
            latest_probe = probe_loss_series[-1]["loss"] if probe_loss_series else None
            cands = (
                [{"id": "final", "step": _int_num(active.get("step")), "val_loss": latest_val, "probe_loss": latest_probe}]
                if (latest_val is not None or active.get("step") is not None)
                else []
            )
            post_train_obj = {
                "run": active_run_slug,
                "status": pt_status,
                "outcome": decision if pt_status in ("done", "failed") else None,
                "started_at": _iso_tz(next((s.get("started_at") for s in raw_stages if isinstance(s, dict) and s.get("name") in _POST_TRAIN_STAGES and s.get("started_at")), None)),
                "finished_at": _iso_tz(next((s.get("finished_at") for s in reversed(raw_stages) if isinstance(s, dict) and s.get("name") in _POST_TRAIN_STAGES and s.get("finished_at")), None)) if pt_status in ("done", "failed") else None,
                "current_step": current_step,
                "current_candidate": "final" if pt_status == "running" else None,
                "updated_at": active_updated_iso,
                "steps_done": pt_done,
                "steps_total": len(pt_stages),
                "steps": [{"id": s["id"], "status": s["status"]} for s in pt_stages],
                "candidates": cands,
            }

    # ── hosts (strictly generic keys: train_host, optional serve_host) ───────
    hosts_file = _read_json(cfg.work_dir / "hosts_state.json") or {}
    hosts_obj: dict[str, Any] = {}
    for host_key in _GENERIC_HOSTS:
        if isinstance(hosts_file.get(host_key), dict):
            hosts_obj[host_key] = _sanitize_host(hosts_file[host_key])

    train_host = hosts_obj.get("train_host") or {
        "reachable": True,
        "boot_at": None,
        "boot_explained": None,
        "disk": [],
        "gpu": None,
        "gpu_history_24h": [],
        "failed_units": 0,
        "gpu_role": None,
        "window": None,
        "business": None,
        "watchdog": None,
        "services": [],
    }
    # Populate local disk usage under generic mount slug "data" (never leak real paths).
    if not train_host["disk"] and cfg.work_dir.exists():
        try:
            du = shutil.disk_usage(cfg.work_dir)
            gib = float(1024 ** 3)
            train_host["disk"] = [{
                "mount": "data",
                "free_gib": round(du.free / gib, 1),
                "total_gib": round(du.total / gib, 1),
            }]
        except OSError:
            pass
    # Merge GPU snapshot from active run or work_dir
    if train_host["gpu"] is None:
        gpu_source_dir = active_dir if (active_dir and (active_dir / "gpu_state.json").is_file()) else cfg.work_dir
        raw_gpu = _extract_gpu_snapshot(gpu_source_dir) if gpu_source_dir else None
        if raw_gpu:
            train_host["gpu"] = {
                "temp_c": _finite_num(raw_gpu.get("temp_c")),
                "power_w": _finite_num(raw_gpu.get("power_w")),
                "power_limit_w": _finite_num(raw_gpu.get("power_limit_w")),
                "util_pct": _finite_num(raw_gpu.get("util_pct")),
                "vram_used_mib": _finite_num(raw_gpu.get("vram_used_mib")),
                "vram_total_mib": _finite_num(raw_gpu.get("vram_total_mib")),
                "at": _iso_tz(raw_gpu.get("at")) or _mtime_iso(gpu_source_dir / "gpu_state.json") or active_updated_iso,
            }
    if not train_host["gpu_history_24h"]:
        for hist_path in (
            ([active_dir / "gpu_history.jsonl"] if active_dir else []) + [cfg.work_dir / "gpu_history.jsonl"]
        ):
            if hist_path.is_file():
                train_host["gpu_history_24h"] = _sanitize_gpu_history(hist_path)
                break
    # Reflect planned service pause while an active GPU stage holds the GPU
    if planned_pause and pipeline_obj and pipeline_obj.get("status") == "running":
        active_st = pipeline_obj.get("active_stage")
        is_post = active_st in _POST_TRAIN_STAGES
        pause_reason = "post_train_window" if is_post else ("train_window" if active_st in _TRAIN_STAGES else "gym_stage_pause")
        train_host["gpu_role"] = train_host["gpu_role"] or ("eval" if active_st in ("eval", "judge") else "train")
        services = list(train_host.get("services") or [])
        existing = next((s for s in services if s.get("id") == planned_pause), None)
        if existing is None:
            services.append({
                "id": planned_pause,
                "state": "down",
                "planned": True,
                "reason": pause_reason,
                "until": None,
            })
        elif existing.get("state") in ("down", "degraded") and not existing.get("planned"):
            existing["planned"] = True
            existing["reason"] = existing.get("reason") or pause_reason
        train_host["services"] = services
    hosts_obj["train_host"] = train_host

    # ── scorecards, data, schedule, last_night, alerts, timeline ─────────────
    scorecards = _collect_scorecards(cfg)
    data_obj = _sanitize_data(
        _read_json(cfg.work_dir / "data_state.json"),
        round_id=round_obj["id"] if round_obj else None,
        recipe=round_obj["recipe"] if round_obj else None,
        train_rows=round_obj["dataset"]["train_rows"] if (round_obj and round_obj.get("dataset")) else None,
        val_rows=round_obj["dataset"]["val_rows"] if (round_obj and round_obj.get("dataset")) else None,
        built_at=active_updated_iso,
    )

    schedule: list[dict[str, Any]] = []
    sched_doc = _read_json(cfg.work_dir / "schedule.json")
    if isinstance(sched_doc, dict) and isinstance(sched_doc.get("schedule"), list):
        for item in sched_doc["schedule"][:50]:
            if isinstance(item, dict) and _iso_tz(item.get("at")) and _slug(item.get("kind")):
                schedule.append({
                    "at": _iso_tz(item.get("at")),
                    "kind": _slug(item.get("kind")),
                    "host": _slug(item.get("host")),
                })
    if training_obj and training_obj.get("status") == "running" and training_obj.get("eta"):
        schedule.append({"at": training_obj["eta"], "kind": "train_eta", "host": "train_host"})
    schedule.sort(key=lambda e: e["at"])

    last_night = _sanitize_last_night(_read_json(cfg.work_dir / "last_night.json"))

    alerts_doc = _read_json(cfg.work_dir / "alerts.json")
    raw_alerts = alerts_doc.get("alerts") if isinstance(alerts_doc, dict) else []
    alerts = _sanitize_alerts(raw_alerts)
    if pipeline_obj and pipeline_obj.get("status") == "failed":
        kind = "post_train_failed" if (round_obj and round_obj.get("phase") == "post_train") else "train_stalled"
        if not any(a["kind"] == kind for a in alerts):
            alerts.append({
                "kind": kind,
                "host": "train_host",
                "since": active_updated_iso,
                "severity": "critical",
                "count": 1,
                "service": None,
                "reason": pipeline_obj.get("reason"),
            })
    gpu_temp = (train_host.get("gpu") or {}).get("temp_c")
    if isinstance(gpu_temp, (int, float)) and gpu_temp >= 85.0 and not any(a["kind"] == "gpu_hot" for a in alerts):
        alerts.append({
            "kind": "gpu_hot",
            "host": "train_host",
            "since": (train_host.get("gpu") or {}).get("at") or active_updated_iso,
            "severity": "warn",
            "count": 1,
            "service": None,
            "reason": None,
        })

    timeline = _build_timeline(runs_list)

    # ── service sources ──────────────────────────────────────────────────────
    snap_age = _age_seconds(active_updated_iso, now_dt)
    sources: list[dict[str, Any]] = [
        {
            "id": "train_progress",
            "host": "train_host",
            "ok": cfg.runs_dir.is_dir(),
            "age_s": snap_age,
            "error": None if cfg.runs_dir.is_dir() else "missing",
        }
    ]
    if pipeline_obj is not None:
        sources.append({
            "id": "post_train",
            "host": "train_host",
            "ok": True,
            "age_s": snap_age,
            "error": None,
        })
    if interim_evals or scorecards:
        sources.append({
            "id": "gates",
            "host": "train_host",
            "ok": True,
            "age_s": snap_age,
            "error": None,
        })
    if serving_champion is not None:
        sources.append({
            "id": "promotion",
            "host": "train_host",
            "ok": True,
            "age_s": _age_seconds(serving_champion.get("promoted_at"), now_dt),
            "error": None,
        })

    return {
        "schema": SCHEMA_ID_V2,
        "generated_at": generated_at,
        "service": {
            "version": _slug(__version__) or "0.1.0",
            "code_commit": "0000000",
            "snapshot_age_s": snap_age if snap_age is not None else 0,
            "sources": sources,
        },
        "round": round_obj,
        "serving_champion": serving_champion,
        "pipeline": pipeline_obj,
        "training": training_obj,
        "post_train": post_train_obj,
        "interim_evals": interim_evals,
        "scorecards": scorecards,
        "data": data_obj,
        "generation": None,
        "token_plan": None,
        "hosts": hosts_obj,
        "schedule": schedule,
        "last_night": last_night,
        "alerts": alerts,
        "timeline": timeline,
    }


def compute_etag(doc: dict[str, Any]) -> str:
    """Compute a stable quoted ETag ignoring wall-clock tick fields."""
    stable = dict(doc)
    stable.pop("generated_at", None)
    svc = stable.get("service")
    if isinstance(svc, dict):
        svc_copy = dict(svc)
        svc_copy.pop("snapshot_age_s", None)
        if isinstance(svc_copy.get("sources"), list):
            svc_copy["sources"] = [
                {k: v for k, v in s.items() if k != "age_s"} if isinstance(s, dict) else s
                for s in svc_copy["sources"]
            ]
        stable["service"] = svc_copy
    rnd = stable.get("round")
    if isinstance(rnd, dict):
        rnd_copy = dict(rnd)
        rnd_copy.pop("extract_age_s", None)
        stable["round"] = rnd_copy
    payload = json.dumps(stable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f'"{hashlib.sha256(payload).hexdigest()[:32]}"'


def etag_matches(if_none_match: str | None, etag: str) -> bool:
    """Return True if an `If-None-Match` header matches *etag* (weak or strong)."""
    if not if_none_match:
        return False
    raw = if_none_match.strip()
    if raw == "*":
        return True
    target = etag.strip()
    for part in raw.split(","):
        tok = part.strip()
        if tok.startswith("W/"):
            tok = tok[2:].strip()
        if tok == target:
            return True
    return False
