"""Tests for `GET /v2/status` (`gym-status/2`) and `/v2/health` in `oara-gym serve-status`."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oara_gym.config import ControlServiceConfig, GymConfig, ServiceConfig
from oara_gym.server import create_status_app
from oara_gym.status_v2 import SCHEMA_ID_V2

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,39}$")
_ETAG_RE = re.compile(r'^(?:W/)?"[\x21\x23-\x7e]{0,200}"$')
_ISO_TZ_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$")


def _make_cfg(tmp_path: Path) -> GymConfig:
    return GymConfig(
        prometheus_url="http://127.0.0.1:8005",
        work_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        control_dir=tmp_path / "control",
        recipes_dir=tmp_path / "recipes",
        status_service=ServiceConfig(host="127.0.0.1", port=18097, token_env="TEST_V2_READ_TOK"),
        control_service=ControlServiceConfig(enabled=False),
    )


def _seed_live_dpo_workspace(cfg: GymConfig) -> Path:
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    champ = cfg.models_dir / "armilla-9b-v01-q5_k_m.gguf"
    champ.write_bytes(b"gguf")
    (cfg.models_dir / "active.gguf").symlink_to(champ)

    run_dir = cfg.runs_dir / "9b-r32-r8-dpo"
    eval_dir = run_dir / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Training log with planted free-text secrets that must never leak.
    rows = []
    for step in range(1, 121):
        rows.append({
            "step": step,
            "loss": round(0.85 - step * 0.003, 4),
            "grad_norm": round(3.8 - step * 0.01, 3),
            "reward_chosen": round(-0.2 + step * 0.001, 4),
            "reward_rejected": round(-0.9 - step * 0.002, 4),
            "sec_per_step": 14.5,
            "prompt": "SECRET TRACE TEXT MUST NEVER APPEAR IN V2 STATUS",
        })
    (run_dir / "train-log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (run_dir / "run_state.json").write_text(
        json.dumps({
            "started_at": "2026-12-01T20:00:00Z",
            "progress": {
                "step": 120,
                "total_steps": 120,
                "epoch": 1.0,
                "epochs": 1,
                "tokens_per_s": 1420.5,
                "updated_at": "2026-12-01T22:10:00Z",
            },
            "val_history": [
                {"step": 60, "val_loss": 0.45, "val_acc": 0.79},
                {"step": 120, "val_loss": 0.391, "val_acc": 0.835},
            ],
            "checkpoints": [60, 120],
        }),
        encoding="utf-8",
    )
    (run_dir / "baseline_scores.json").write_text(
        json.dumps({"eval-tools": 0.848, "eval-injection": 0.995}),
        encoding="utf-8",
    )
    (eval_dir / "eval-tools.summary.json").write_text(
        json.dumps({
            "sets": {
                "eval-tools": {
                    "metrics": {"task_success": {"rate": 0.86}},
                    "counts": {"scored": 329, "cases": 329, "p50_latency_s": 2.41},
                }
            }
        }),
        encoding="utf-8",
    )
    (eval_dir / "eval-longctx.summary.json").write_text(
        json.dumps({
            "suite": "eval-longctx",
            "metric": "recall",
            "status": "running",
            "candidate_pts": 83.5,
            "champion_pts": 82.2,
            "scored": 146,
            "total": 180,
            "sec_per_case": 6.4,
            "updated_at": "2026-12-01T22:59:40Z",
            "note": "PLANTED FREE TEXT NOTE",
        }),
        encoding="utf-8",
    )
    (run_dir / "gpu_state.json").write_text(
        json.dumps({
            "temp_c": 67,
            "power_w": 295,
            "power_limit_w": 450,
            "util_pct": 94,
            "vram_used_mib": 19200,
            "vram_total_mib": 24564,
            "at": "2026-12-01T22:59:45Z",
        }),
        encoding="utf-8",
    )
    (run_dir / "pipeline_state.json").write_text(
        json.dumps({
            "schema": "oara-gym-pipeline-state/1",
            "run_id": "9b-r32-r8-dpo",
            "round": "r8",
            "recipe": "phase4-dpo",
            "base": {"hf_repo": "Org/Qwen3.5-9B"},
            "dataset_rows": 8663,
            "val_rows": 361,
            "status": "running",
            "active_stage": "eval",
            "planned_service_pause": "business_model",
            "updated_at": "2026-12-01T22:59:45Z",
            "stages": [
                {"name": "prepare_data", "status": "done", "done": 8663, "total": 8663, "unit": "pairs", "finished_at": "2026-12-01T19:55:00Z"},
                {"name": "train_dpo", "status": "done", "done": 120, "total": 120, "unit": "steps", "started_at": "2026-12-01T20:00:00Z", "finished_at": "2026-12-01T22:10:00Z"},
                {"name": "quantize", "status": "done", "metric_label": "ppl", "metric_value": 10.78, "started_at": "2026-12-01T22:11:00Z", "finished_at": "2026-12-01T22:20:00Z"},
                {"name": "eval", "status": "running", "done": 2, "total": 5, "unit": "suites", "sec_per_unit": 2.5, "started_at": "2026-12-01T22:21:00Z"},
                {"name": "judge", "status": "pending", "reason": "Free text reason MUST be dropped"},
                {"name": "gate", "status": "pending"},
                {"name": "promote", "status": "pending"},
            ],
        }),
        encoding="utf-8",
    )
    return run_dir


def test_v2_and_v1_share_token_auth_and_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    token = "beacon-test-token-1234567890"
    monkeypatch.setenv("TEST_V2_READ_TOK", token)
    _seed_live_dpo_workspace(cfg)

    client = TestClient(create_status_app(cfg))

    # Health endpoints remain open with no-store
    for path in ("/health", "/v1/health", "/v2/health"):
        r = client.get(path)
        assert r.status_code == 200
        assert r.headers.get("cache-control") == "no-store"
    assert client.get("/v2/health").json()["schema"] == SCHEMA_ID_V2

    # Both /v1/status and /v2/status enforce the same bearer token
    for path in ("/v1/status", "/v2/status"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer wrong-token"}).status_code == 401

    hdr = {"Authorization": f"Bearer {token}"}
    r_v1 = client.get("/v1/status", headers=hdr)
    r_v2 = client.get("/v2/status", headers=hdr)
    assert r_v1.status_code == 200
    assert r_v1.json()["schema"] == "oara-gym-status/1"
    assert r_v2.status_code == 200
    assert r_v2.json()["schema"] == SCHEMA_ID_V2


def test_v2_status_etag_and_304_not_modified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    token = "beacon-etag-token-1234567890"
    monkeypatch.setenv("TEST_V2_READ_TOK", token)
    run_dir = _seed_live_dpo_workspace(cfg)

    client = TestClient(create_status_app(cfg))
    hdr = {"Authorization": f"Bearer {token}"}

    r1 = client.get("/v2/status", headers=hdr)
    assert r1.status_code == 200
    etag1 = r1.headers.get("etag")
    assert etag1 is not None and _ETAG_RE.match(etag1)
    assert r1.headers.get("cache-control") == "no-store"

    # Unchanged disk state -> 304 Not Modified with empty body
    r2 = client.get("/v2/status", headers={**hdr, "If-None-Match": etag1})
    assert r2.status_code == 304
    assert r2.content == b""
    assert r2.headers.get("etag") == etag1

    # Unauthenticated request with matching ETag still gets 401 (never 304)
    r_unauth = client.get("/v2/status", headers={"If-None-Match": etag1})
    assert r_unauth.status_code == 401

    # Mutate disk state -> new ETag and 200 OK
    gpu = json.loads((run_dir / "gpu_state.json").read_text(encoding="utf-8"))
    gpu["temp_c"] = 71
    (run_dir / "gpu_state.json").write_text(json.dumps(gpu), encoding="utf-8")

    r3 = client.get("/v2/status", headers={**hdr, "If-None-Match": etag1})
    assert r3.status_code == 200
    assert r3.headers.get("etag") != etag1
    assert r3.json()["hosts"]["train_host"]["gpu"]["temp_c"] == 71


def test_v2_status_shape_sanitization_and_zero_free_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    monkeypatch.delenv("TEST_V2_READ_TOK", raising=False)
    _seed_live_dpo_workspace(cfg)

    # Plant custom host key and free-text alert that must be dropped/sanitized
    (cfg.work_dir / "hosts_state.json").write_text(
        json.dumps({
            "secret-personal-box.local": {"reachable": True},
            "train_host": {
                "reachable": True,
                "disk": [{"mount": "data", "free_gib": 140.5, "total_gib": 500.0}],
                "services": [{"id": "tunnel", "state": "up", "planned": False}],
            },
        }),
        encoding="utf-8",
    )
    (cfg.work_dir / "alerts.json").write_text(
        json.dumps({
            "alerts": [
                {"kind": "disk_low", "host": "train_host", "severity": "warn", "reason": "disk_floor", "since": "2026-12-01T22:40:00Z"},
                {"kind": "Alert with spaces", "host": "train_host", "severity": "critical"},
            ]
        }),
        encoding="utf-8",
    )

    client = TestClient(create_status_app(cfg))
    resp = client.get("/v2/status")
    assert resp.status_code == 200
    doc = resp.json()
    raw = json.dumps(doc)

    # Zero free text, zero planted secrets, zero non-generic hostnames
    assert "SECRET TRACE TEXT" not in raw
    assert "PLANTED FREE TEXT" not in raw
    assert "Free text reason" not in raw
    assert "secret-personal-box" not in raw
    assert "Alert with spaces" not in raw
    assert set(doc["hosts"].keys()) == {"train_host"}
    assert _ISO_TZ_RE.match(doc["generated_at"])

    # Round, serving champion, pipeline, training, post_train, interim_evals
    assert doc["round"]["id"] == "r8"
    assert doc["round"]["run_id"] == "9b-r32-r8-dpo"
    assert doc["round"]["number"] == 8
    assert doc["round"]["base"] == "qwen3.5-9b"
    assert doc["round"]["recipe"] == "phase4-dpo"
    assert doc["round"]["phase"] == "post_train"
    assert doc["round"]["dataset"]["train_rows"] == 8663
    assert doc["round"]["dataset"]["val_rows"] == 361

    assert doc["serving_champion"]["id"] == "armilla-9b-v01-q5_k_m"
    assert doc["serving_champion"]["quant"] == "q5_k_m"
    assert _ISO_TZ_RE.match(doc["serving_champion"]["promoted_at"])

    assert doc["pipeline"]["run_id"] == "9b-r32-r8-dpo"
    assert doc["pipeline"]["active_stage"] == "eval"
    assert doc["pipeline"]["planned_service_pause"] == "business_model"
    assert len(doc["pipeline"]["stages"]) == 7
    assert doc["pipeline"]["stages"][4]["reason"] is None  # free text dropped

    tr = doc["training"]
    assert tr["status"] == "done"
    assert tr["step"] == 120
    assert tr["total_steps"] == 120
    assert tr["sec_per_step"] == 14.5
    assert len(tr["train_loss"]) == 120
    assert len(tr["val_loss"]) == 2
    assert len(tr["val_acc"]) == 2
    assert len(tr["grad_norm"]) == 120
    assert len(tr["reward_margin"]) == 120
    assert len(tr["checkpoints"]) == 2

    pt = doc["post_train"]
    assert pt["status"] == "running"
    assert pt["current_step"] == "eval-longctx"
    assert pt["steps_done"] == 1
    assert pt["steps_total"] == 5

    evals = {e["suite"]: e for e in doc["interim_evals"]}
    assert evals["eval-tools"]["delta_pts"] == 1.2
    assert evals["eval-longctx"]["scored"] == 146

    # Planned service pause surfaced cleanly on train_host.services
    svcs = {s["id"]: s for s in doc["hosts"]["train_host"]["services"]}
    assert svcs["business_model"]["state"] == "down"
    assert svcs["business_model"]["planned"] is True
    assert svcs["business_model"]["reason"] == "post_train_window"
    assert svcs["tunnel"]["state"] == "up"

    # Only sanitized alert survived
    assert len(doc["alerts"]) == 1
    assert doc["alerts"][0]["kind"] == "disk_low"
    assert doc["alerts"][0]["reason"] == "disk_floor"

    # Every string in the document (except schema & ISO timestamps) has zero spaces
    def _check_strings(node: object) -> None:
        if isinstance(node, str):
            assert " " not in node, f"unexpected space in string: {node!r}"
        elif isinstance(node, dict):
            for k, v in node.items():
                assert " " not in str(k)
                _check_strings(v)
        elif isinstance(node, list):
            for item in node:
                _check_strings(item)

    _check_strings(doc)


def test_v2_status_idle_empty_workspace(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    client = TestClient(create_status_app(cfg))
    resp = client.get("/v2/status")
    assert resp.status_code == 200
    doc = resp.json()
    assert doc["schema"] == SCHEMA_ID_V2
    assert doc["round"] is None
    assert doc["training"] is None
    assert doc["post_train"] is None
    assert doc["pipeline"] is None
    assert doc["serving_champion"] is None
    assert doc["interim_evals"] == []
    assert doc["scorecards"] == []
    assert "train_host" in doc["hosts"]
