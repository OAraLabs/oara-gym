"""Strict wire-contract tests matching Beacon PR #71 (src/shared/gym-control.ts)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from oara_gym.config import ControlServiceConfig, GymConfig, ServiceConfig
from oara_gym.control import BEACON_PLAN_KEYS, create_control_app

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,39}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
OP_STATUSES = {"running", "done", "failed", "stopped", "unknown"}


def _assert_beacon_plan_valid(plan: dict[str, Any]) -> None:
    """Exact Python mirror of Beacon PR #71's strict ``parseGymPlan()`` rules."""
    assert set(plan.keys()) == set(BEACON_PLAN_KEYS), f"unexpected keys: {set(plan.keys())}"
    assert SLUG_RE.match(plan["plan_id"])
    assert HEX64_RE.match(plan["plan_hash"])
    assert isinstance(plan["expires_at"], str) and "T" in plan["expires_at"]
    assert plan["action"] in ("promote", "rollback")

    for side in ("from", "to"):
        ref = plan[side]
        assert set(ref.keys()) == {"model", "recipe", "round"}
        assert SLUG_RE.match(ref["model"])
        for opt in ("recipe", "round"):
            assert ref[opt] is None or SLUG_RE.match(ref[opt])

    seen_paths: list[str] = []
    for ch in plan["changes"]:
        assert set(ch.keys()) == {"path", "from", "to"}
        assert 1 <= len(ch["path"]) <= 8
        for seg in ch["path"]:
            assert SLUG_RE.match(seg)
        assert ch["from"] != ch["to"]
        key = "\x00".join(ch["path"])
        assert not any(k == key or k.startswith(f"{key}\x00") or key.startswith(f"{k}\x00") for k in seen_paths)
        seen_paths.append(key)

    for touch in plan["touches"]:
        assert set(touch.keys()) == {"host", "what"}
        assert touch["host"] in ("train_host", "serve_host")
        assert SLUG_RE.match(touch["what"]) and touch["what"] != "none"

    for r in plan["restarts"]:
        assert SLUG_RE.match(r) and r != "none"

    gate = plan["gate"]
    assert set(gate.keys()) == {"verdict", "held"}
    assert gate["verdict"] in ("pass", "fail", None)
    assert isinstance(gate["held"], bool)
    assert isinstance(plan["rollback_available"], bool)

    if plan["refusal"] is None:
        if plan["action"] == "promote":
            assert SLUG_RE.match(plan["candidate"])
            assert HEX64_RE.match(plan["candidate_sha256"])
            assert plan["to"]["model"] == plan["candidate"]
        else:
            assert plan["candidate"] is None
            assert plan["candidate_sha256"] is None
    else:
        assert SLUG_RE.match(plan["refusal"])


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[GymConfig, dict[str, str]]:
    cfg = GymConfig(
        work_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        control_dir=tmp_path / "control",
        status_service=ServiceConfig(token_env="TEST_BEACON_READ"),
        control_service=ControlServiceConfig(
            enabled=True,
            token_env="TEST_BEACON_WRITE",
            intent_ttl_s=120,
            min_interval_s=600,
            max_per_day=6,
        ),
    )
    cfg.control_dir.mkdir(parents=True)
    (cfg.control_dir / "ENABLED").write_text("", encoding="utf-8")
    monkeypatch.setenv("TEST_BEACON_WRITE", "write-token-beacon")

    cands = cfg.models_dir / "candidates"
    cands.mkdir(parents=True)
    for name, body in (("model-r5.gguf", b"r5-bytes"), ("model-r6.gguf", b"r6-bytes")):
        (cands / name).write_bytes(body)
        (cands / name).with_suffix(".gate.json").write_text(json.dumps({"passed": True}), encoding="utf-8")

    return cfg, {"Authorization": "Bearer write-token-beacon"}


def test_beacon_capabilities_plan_apply_and_ops_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, hdr = _setup(tmp_path, monkeypatch)
    now = [1_700_000_000.0]
    client = TestClient(create_control_app(cfg, clock=lambda: now[0]))

    # 1. Fail-closed auth on capabilities
    assert client.get("/v1/capabilities").status_code == 401
    r_caps = client.get("/v1/capabilities", headers=hdr)
    assert r_caps.status_code == 200
    caps = r_caps.json()
    assert caps == {"promote": True, "rollback": True, "candidates": ["model-r5.gguf", "model-r6.gguf"]}

    # 2. Rollback plan when nothing is promoted -> valid plan with refusal="nothing_to_roll_back"
    r_rb0 = client.post("/v1/rollback/plan", json={}, headers=hdr)
    assert r_rb0.status_code == 200
    rb0 = r_rb0.json()
    _assert_beacon_plan_valid(rb0)
    assert rb0["refusal"] == "nothing_to_roll_back"
    # Applying a refused plan returns 409
    assert (
        client.post("/v1/apply", json={"plan_id": rb0["plan_id"], "plan_hash": rb0["plan_hash"]}, headers=hdr).status_code
        == 409
    )

    # 3. Promote model-r5 -> strict plan -> apply -> poll /v1/ops/{op_id}
    r_p1 = client.post("/v1/promote/plan", json={"candidate": "model-r5.gguf"}, headers=hdr)
    assert r_p1.status_code == 200
    p1 = r_p1.json()
    _assert_beacon_plan_valid(p1)
    assert p1["refusal"] is None
    assert p1["gate"] == {"verdict": "pass", "held": False}

    r_a1 = client.post("/v1/apply", json={"plan_id": p1["plan_id"], "plan_hash": p1["plan_hash"]}, headers=hdr)
    assert r_a1.status_code == 200
    op_id1 = r_a1.json()["op_id"]
    assert SLUG_RE.match(op_id1)

    r_op1 = client.get(f"/v1/ops/{op_id1}", headers=hdr)
    assert r_op1.status_code == 200
    op1 = r_op1.json()
    assert op1["status"] == "done" and op1["status"] in OP_STATUSES
    assert op1["before_match"] is True and op1["real_untouched"] is True
    assert (cfg.models_dir / "active.gguf").resolve().name == "model-r5.gguf"

    # 4. Promoting already-active model-r5 -> refusal="already_promoted"
    r_dup = client.post("/v1/promote/plan", json={"candidate": "model-r5.gguf"}, headers=hdr)
    assert r_dup.status_code == 200
    dup = r_dup.json()
    _assert_beacon_plan_valid(dup)
    assert dup["refusal"] == "already_promoted"

    # 5. Promote model-r6, then detect plan drift (409) when candidate bytes change before apply
    now[0] += 700.0
    p2 = client.post("/v1/promote/plan", json={"candidate": "model-r6.gguf"}, headers=hdr).json()
    _assert_beacon_plan_valid(p2)
    (cfg.models_dir / "candidates" / "model-r6.gguf").write_bytes(b"r6-mutated-bytes")
    assert (
        client.post("/v1/apply", json={"plan_id": p2["plan_id"], "plan_hash": p2["plan_hash"]}, headers=hdr).status_code
        == 409
    )

    # 6. Fresh plan for model-r6 applies cleanly, then rollback restores model-r5
    p2_fresh = client.post("/v1/promote/plan", json={"candidate": "model-r6.gguf"}, headers=hdr).json()
    _assert_beacon_plan_valid(p2_fresh)
    assert (
        client.post(
            "/v1/apply", json={"plan_id": p2_fresh["plan_id"], "plan_hash": p2_fresh["plan_hash"]}, headers=hdr
        ).status_code
        == 200
    )
    assert (cfg.models_dir / "active.gguf").resolve().name == "model-r6.gguf"

    now[0] += 700.0
    rb = client.post("/v1/rollback/plan", json={}, headers=hdr).json()
    _assert_beacon_plan_valid(rb)
    assert rb["refusal"] is None
    assert rb["from"]["model"] == "model-r6.gguf"
    assert rb["to"]["model"] == "model-r5.gguf"

    r_rb_apply = client.post("/v1/apply", json={"plan_id": rb["plan_id"], "plan_hash": rb["plan_hash"]}, headers=hdr)
    assert r_rb_apply.status_code == 200
    assert (cfg.models_dir / "active.gguf").resolve().name == "model-r5.gguf"
