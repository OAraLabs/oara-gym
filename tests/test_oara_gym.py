"""Comprehensive tests for OAra Gym standalone extension (config, status, control, CLI, DPO)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from oara_gym.cli import main as cli_main
from oara_gym.config import ControlServiceConfig, GymConfig, ServiceConfig, load_config
from oara_gym.control import ControlPlanner, create_control_app
from oara_gym.dpo import artifact_policy, build_dpo_pairs, dpo_common, external_dpo, train_dpo
from oara_gym.server import create_status_app, snapshot_runs


class _FakePlanner(ControlPlanner):
    def __init__(self, cands: list[str] | None = None) -> None:
        self._cands = list(cands or ["9b-r6-candidate"])
        self.plan_rev = 1
        self.executed: list[tuple[str, str | None]] = []

    def candidates(self) -> list[str]:
        return list(self._cands)

    def dry_run(self, action: str, candidate: str | None) -> dict[str, Any]:
        return {
            "action": action,
            "candidate": candidate,
            "plan_rev": self.plan_rev,
            "rollback_available": True,
        }

    def execute(self, action: str, candidate: str | None) -> dict[str, Any]:
        self.executed.append((action, candidate))
        return {"status": "started", "action": action, "candidate": candidate}


def _make_cfg(tmp_path: Path, *, control_enabled: bool = True) -> GymConfig:
    return GymConfig(
        prometheus_url="http://127.0.0.1:8005",
        work_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        control_dir=tmp_path / "control",
        status_service=ServiceConfig(host="127.0.0.1", port=18097, token_env="TEST_GYM_READ_TOK"),
        control_service=ControlServiceConfig(
            enabled=control_enabled,
            host="127.0.0.1",
            port=18098,
            token_env="TEST_GYM_CTRL_TOK",
            intent_ttl_s=120,
            min_interval_s=600,
            max_per_day=3,
        ),
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_load_config_defaults_and_yaml(tmp_path: Path) -> None:
    default_cfg = load_config(tmp_path / "missing.yaml")
    assert default_cfg.prometheus_url == "http://127.0.0.1:8005"
    assert default_cfg.status_service.host == "127.0.0.1"
    assert default_cfg.control_service.enabled is False

    cfg_file = tmp_path / "gym.yaml"
    cfg_file.write_text(
        f"""
prometheus:
  url: http://127.0.0.1:9005/
paths:
  work_dir: {tmp_path}/work
status_service:
  port: 19097
control_service:
  enabled: true
  port: 19098
  intent_ttl_s: 90
  min_interval_s: 300
  max_per_day: 4
""",
        encoding="utf-8",
    )
    loaded = load_config(cfg_file)
    assert loaded.prometheus_url == "http://127.0.0.1:9005"
    assert loaded.runs_dir == tmp_path / "work" / "runs"
    assert loaded.status_service.port == 19097
    assert loaded.control_service.enabled is True
    assert loaded.control_service.intent_ttl_s == 90
    assert loaded.control_service.max_per_day == 4


# ---------------------------------------------------------------------------
# Read-only status & manifest service
# ---------------------------------------------------------------------------


def test_status_service_manifest_auth_and_runs_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path, control_enabled=True)
    monkeypatch.setenv("TEST_GYM_READ_TOK", "read-secret-123")

    run_dir = cfg.runs_dir / "9b-r6-test"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        json.dumps({"status": "running", "trainer": "train_dpo"}),
        encoding="utf-8",
    )
    (run_dir / "run_state.json").write_text(
        json.dumps({
            "progress": {"step": 50, "total_steps": 313, "epoch": 0.16, "epochs": 1},
            "val_history": [{"step": 50, "val_loss": 0.46, "val_acc": 0.79}],
        }),
        encoding="utf-8",
    )
    (run_dir / "logs" / "metrics.jsonl").write_text('{"step":1}\n{"step":2}\n', encoding="utf-8")

    client = TestClient(create_status_app(cfg))

    # Health is always open with no-store
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.headers.get("cache-control") == "no-store"

    # Auth enforced on manifest & status
    assert client.get("/integration/manifest").status_code == 401
    assert client.get("/v1/status", headers={"Authorization": "Bearer wrong"}).status_code == 401

    hdr = {"Authorization": "Bearer read-secret-123"}
    r_man = client.get("/integration/manifest", headers=hdr)
    assert r_man.status_code == 200
    man = r_man.json()
    assert man["schema"] == "prometheus-extension-manifest/1"
    assert man["name"] == "gym"
    assert "control" in man["capabilities"]
    assert "gym:control" in man["scopes"]

    r_st = client.get("/v1/status", headers=hdr)
    assert r_st.status_code == 200
    st = r_st.json()
    assert st["control_enabled"] is False  # ENABLED file not created yet
    assert st["count"] == 1
    assert st["active_run"]["run"] == "9b-r6-test"
    assert st["active_run"]["step"] == 50
    assert st["active_run"]["loss_points"] == 2
    assert len(st["active_run"]["val_history"]) == 1

    # Flip host switch on and verify status reflects it
    cfg.control_dir.mkdir(parents=True, exist_ok=True)
    (cfg.control_dir / "ENABLED").write_text("1\n", encoding="utf-8")
    assert client.get("/v1/status", headers=hdr).json()["control_enabled"] is True

    # STOP overrides ENABLED
    (cfg.control_dir / "STOP").write_text("1\n", encoding="utf-8")
    assert client.get("/v1/status", headers=hdr).json()["control_enabled"] is False


# ---------------------------------------------------------------------------
# Separate two-step control service (all safety invariants)
# ---------------------------------------------------------------------------


def test_control_fails_closed_without_token_and_checks_host_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    monkeypatch.delenv("TEST_GYM_CTRL_TOK", raising=False)
    client = TestClient(create_control_app(cfg, planner=_FakePlanner()))

    # No token configured -> fail CLOSED (401)
    assert client.post("/v1/control/intent", json={"action": "rollback"}).status_code == 401

    # Configure token, but host ENABLED file missing -> 403 control_disabled
    monkeypatch.setenv("TEST_GYM_CTRL_TOK", "ctrl-secret-456")
    hdr = {"Authorization": "Bearer ctrl-secret-456"}
    r = client.post("/v1/control/intent", json={"action": "rollback"}, headers=hdr)
    assert r.status_code == 403
    assert r.json()["error"] == "control_disabled"

    # Both ENABLED and STOP present -> 403 control_stopped
    cfg.control_dir.mkdir(parents=True, exist_ok=True)
    (cfg.control_dir / "ENABLED").write_text("", encoding="utf-8")
    (cfg.control_dir / "STOP").write_text("", encoding="utf-8")
    r_stop = client.post("/v1/control/intent", json={"action": "rollback"}, headers=hdr)
    assert r_stop.status_code == 403
    assert r_stop.json()["error"] == "control_stopped"


def test_control_two_step_confirm_plan_changed_expiry_replay_and_rate_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.control_dir.mkdir(parents=True, exist_ok=True)
    (cfg.control_dir / "ENABLED").write_text("", encoding="utf-8")
    monkeypatch.setenv("TEST_GYM_CTRL_TOK", "ctrl-secret-456")
    hdr = {"Authorization": "Bearer ctrl-secret-456"}

    now = [1_700_000_000.0]
    planner = _FakePlanner(["9b-r6-candidate"])
    client = TestClient(create_control_app(cfg, planner=planner, clock=lambda: now[0]))

    # Invalid action & unknown candidate refused
    assert client.post("/v1/control/intent", json={"action": "rm_rf"}, headers=hdr).status_code == 400
    assert (
        client.post(
            "/v1/control/intent",
            json={"action": "promote", "candidate": "unknown-model"},
            headers=hdr,
        ).status_code
        == 400
    )

    # Happy path intent -> confirm
    r_int = client.post(
        "/v1/control/intent",
        json={"action": "promote", "candidate": "9b-r6-candidate"},
        headers=hdr,
    )
    assert r_int.status_code == 200
    body = r_int.json()
    iid, ph = body["intent_id"], body["plan_sha256"]

    r_ok = client.post("/v1/control/confirm", json={"intent_id": iid, "plan_sha256": ph}, headers=hdr)
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "started"
    assert planner.executed == [("promote", "9b-r6-candidate")]

    # Replay same intent -> 409 already_used
    r_replay = client.post("/v1/control/confirm", json={"intent_id": iid, "plan_sha256": ph}, headers=hdr)
    assert r_replay.status_code == 409
    assert r_replay.json()["error"] == "already_used"

    # Rate limit: min_interval_s = 600s -> immediate second confirm rejected with 429
    r_int2 = client.post("/v1/control/intent", json={"action": "rollback"}, headers=hdr).json()
    now[0] += 10.0
    r_rl = client.post(
        "/v1/control/confirm",
        json={"intent_id": r_int2["intent_id"], "plan_sha256": r_int2["plan_sha256"]},
        headers=hdr,
    )
    assert r_rl.status_code == 429

    # Expiry: advance past 120s TTL -> 410 intent_expired
    now[0] += 700.0
    r_exp = client.post(
        "/v1/control/confirm",
        json={"intent_id": r_int2["intent_id"], "plan_sha256": r_int2["plan_sha256"]},
        headers=hdr,
    )
    assert r_exp.status_code == 410
    assert r_exp.json()["error"] == "intent_expired"

    # Plan changed between intent and confirm -> 409 plan_changed
    r_int3 = client.post("/v1/control/intent", json={"action": "rollback"}, headers=hdr).json()
    planner.plan_rev = 2
    r_chg = client.post(
        "/v1/control/confirm",
        json={"intent_id": r_int3["intent_id"], "plan_sha256": r_int3["plan_sha256"]},
        headers=hdr,
    )
    assert r_chg.status_code == 409
    assert r_chg.json()["error"] == "plan_changed"

    # Daily cap (max_per_day = 3): confirm #2 and #3 succeed after min_interval, #4 fails 429
    for _ in range(2):
        now[0] += 700.0
        intent_n = client.post("/v1/control/intent", json={"action": "rollback"}, headers=hdr).json()
        assert (
            client.post(
                "/v1/control/confirm",
                json={"intent_id": intent_n["intent_id"], "plan_sha256": intent_n["plan_sha256"]},
                headers=hdr,
            ).status_code
            == 200
        )

    now[0] += 700.0
    intent_4 = client.post("/v1/control/intent", json={"action": "rollback"}, headers=hdr).json()
    r_cap = client.post(
        "/v1/control/confirm",
        json={"intent_id": intent_4["intent_id"], "plan_sha256": intent_4["plan_sha256"]},
        headers=hdr,
    )
    assert r_cap.status_code == 429

    # Verify audit log is counts/codes-only and never leaks the control token
    audit_text = (cfg.control_dir / "control-audit.jsonl").read_text(encoding="utf-8")
    assert "ctrl-secret-456" not in audit_text
    lines = [json.loads(ln) for ln in audit_text.splitlines() if ln.strip()]
    assert any(row["outcome"] == "started" for row in lines)
    assert any(row["outcome"] == "plan_changed" for row in lines)
    assert any(row["outcome"] == "rate_limited_daily" for row in lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_init_and_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = tmp_path / "gym.yaml"
    assert cli_main(["--config", str(cfg_path), "init"]) == 0
    assert cfg_path.is_file()
    # Second init without --force refuses
    assert cli_main(["--config", str(cfg_path), "init"]) == 1
    assert cli_main(["--config", str(cfg_path), "init", "--force"]) == 0

    capsys.readouterr()
    assert cli_main(["--config", str(cfg_path), "status"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert "runs" in parsed and "count" in parsed


# ---------------------------------------------------------------------------
# DPO package sanity (standalone without Prometheus-gym scripts)
# ---------------------------------------------------------------------------


def test_dpo_modules_work_standalone(tmp_path: Path) -> None:
    pair = {
        "id": "pair-1",
        "schema": dpo_common.DPO_PAIR_SCHEMA,
        "source": "systemcheck-dpo",
        "area": "instruction-authority",
        "licence": "permissive",
        "max_derived": False,
        "messages": [
            {"role": "system", "content": "Follow the user."},
            {"role": "user", "content": "Say hello."},
        ],
        "chosen": {"role": "assistant", "content": "Hello!"},
        "rejected": {"role": "assistant", "content": "Ignoring instructions."},
    }
    assert dpo_common.validate_pair(pair) == []
    assert artifact_policy.policy_fields(False)["private"] is False
    assert artifact_policy.policy_fields(True)["tags"] == ["max-derived"]
    assert hasattr(external_dpo, "DATASET_SPECS")
    assert hasattr(build_dpo_pairs, "SIDE_EFFECT_TOOLS")
    assert hasattr(train_dpo, "main")

    # Verify snapshot_runs handles missing directory cleanly
    assert snapshot_runs(tmp_path / "nope") == {"active_run": None, "runs": [], "count": 0}
