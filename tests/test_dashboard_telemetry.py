"""Tests for Gym Dashboard UX telemetry in oara-gym /v1/status and pipeline_state.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from oara_gym.config import ControlServiceConfig, GymConfig, ServiceConfig
from oara_gym.runner import RecipeSpec, execute_recipe
from oara_gym.server import create_status_app, snapshot_runs


def _make_cfg(tmp_path: Path) -> GymConfig:
    return GymConfig(
        prometheus_url="http://127.0.0.1:8005",
        work_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        control_dir=tmp_path / "control",
        recipes_dir=tmp_path / "recipes",
        status_service=ServiceConfig(host="127.0.0.1", port=18097, token_env="TEST_DASH_TOK"),
        control_service=ControlServiceConfig(enabled=False),
    )


def test_dpo_health_series_and_downsampling(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "9b-dpo-live"
    run_dir.mkdir(parents=True)

    # Write 500 rows with a planted secret text field that must never leak.
    rows = []
    for step in range(1, 501):
        rows.append({
            "step": step,
            "grad_norm": round(3.0 + (step % 10) * 0.2, 3),
            "reward_chosen": round(-0.5 + step * 0.001, 4),
            "reward_rejected": round(-1.5 - step * 0.001, 4),
            "sec_per_step": 14.2,
            "prompt": "SECRET USER TRACE MUST NEVER APPEAR",
        })
    (run_dir / "train-log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (run_dir / "run_state.json").write_text(
        json.dumps({
            "progress": {"step": 500, "total_steps": 600, "epoch": 0.83, "epochs": 1},
            "val_history": [
                {"step": 100, "val_loss": 0.48, "val_acc": 0.78},
                {"step": 200, "val_loss": 0.41, "val_acc": 0.82},
                {"step": 500, "val_loss": 0.37, "val_acc": 0.845},
            ],
        }),
        encoding="utf-8",
    )

    snap = snapshot_runs(runs_dir)
    serialized = json.dumps(snap)
    assert "SECRET USER TRACE" not in serialized

    active = snap["active_run"]
    assert active is not None
    assert active["run_id"] == "9b-dpo-live"
    health = active["health"]
    assert health["grad_health"] == "ok"
    assert health["sec_per_step"] == 14.2
    assert len(health["grad_norm_series"]) == 400
    assert health["grad_norm_series"][-1]["step"] == 500
    assert len(health["reward_margin_series"]) == 400
    assert abs(health["reward_margin_series"][-1]["value"] - (health["reward_chosen"] - health["reward_rejected"])) < 1e-3
    assert [p["step"] for p in health["val_acc_series"]] == [100, 200, 500]
    assert health["latest_val_acc"] == 0.845


def test_interim_evals_serving_champion_and_planned_pause(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.models_dir.mkdir(parents=True)
    champ = cfg.models_dir / "armilla-9b-v01-q5_k_m.gguf"
    champ.write_bytes(b"gguf")
    (cfg.models_dir / "active.gguf").symlink_to(champ)

    run_dir = cfg.runs_dir / "candidate-r8"
    eval_dir = run_dir / "evals"
    eval_dir.mkdir(parents=True)

    (run_dir / "baseline_scores.json").write_text(
        json.dumps({"eval-tools": 0.708, "eval-injection": 0.995}),
        encoding="utf-8",
    )
    # Scorer v4 style summary
    (eval_dir / "eval-tools.summary.json").write_text(
        json.dumps({
            "sets": {
                "eval-tools": {
                    "metrics": {"task_success": {"rate": 0.848}},
                    "counts": {"scored": 329, "cases": 329, "p50_latency_s": 2.51},
                }
            }
        }),
        encoding="utf-8",
    )
    # Flat summary with planted free text reason
    (eval_dir / "sanity.summary.json").write_text(
        json.dumps({
            "suite": "sanity",
            "metric": "sanity_score",
            "candidate_pts": 94.8,
            "champion_pts": 93.8,
            "scored": 211,
            "total": 211,
            "note": "FREE TEXT MUST NOT LEAK",
        }),
        encoding="utf-8",
    )
    (run_dir / "gpu_state.json").write_text(
        json.dumps({"temp_c": 68, "power_w": 310, "util_pct": 97, "vram_used_mib": 19100, "vram_total_mib": 24564}),
        encoding="utf-8",
    )
    (run_dir / "pipeline_state.json").write_text(
        json.dumps({
            "schema": "oara-gym-pipeline-state/1",
            "run_id": "candidate-r8",
            "recipe": "phase4-dpo",
            "base": {"hf_repo": "Qwen/Qwen3.5-9B"},
            "dataset_rows": 8663,
            "status": "running",
            "active_stage": "eval",
            "planned_service_pause": "business_model",
            "updated_at": "2026-12-01T23:00:00-05:00",
            "stages": [
                {"name": "quantize", "status": "done", "metric_label": "ppl", "metric_value": 10.78},
                {"name": "eval", "status": "running", "done": 2, "total": 5, "unit": "suites", "sec_per_unit": 180.5},
                {"name": "gate", "status": "pending", "reason": "Free text reason dropped"},
            ],
        }),
        encoding="utf-8",
    )

    client = TestClient(create_status_app(cfg))
    resp = client.get("/v1/status")
    assert resp.status_code == 200
    body = resp.json()
    assert "FREE TEXT" not in json.dumps(body)

    assert body["active_run_id"] == "candidate-r8"
    assert body["serving_champion"]["id"] == "armilla-9b-v01-q5_k_m"
    assert body["serving_champion"]["quant"] == "q5_k_m"

    ar = body["active_run"]
    assert ar["planned_service_pause"] == "business_model"
    assert ar["dataset_rows"] == 8663
    assert ar["base_model"] == "Qwen/Qwen3.5-9B"
    assert ar["stages"][0]["metric_label"] == "ppl"
    assert ar["stages"][0]["metric_value"] == 10.78
    assert ar["stages"][1]["done"] == 2
    assert ar["stages"][1]["total"] == 5
    assert "reason" not in ar["stages"][2]  # free text dropped by _slug()

    hb = ar["active_stage_heartbeat"]
    assert hb["stage"] == "eval"
    assert hb["sec_per_unit"] == 180.5
    assert hb["unit"] == "suites"
    assert hb["gpu"]["temp_c"] == 68

    evals = {e["suite"]: e for e in ar["interim_evals"]}
    assert evals["eval-tools"]["candidate_pts"] == 84.8
    assert evals["eval-tools"]["champion_pts"] == 70.8
    assert evals["eval-tools"]["delta_pts"] == 14.0
    assert evals["eval-tools"]["scored"] == 329
    assert evals["sanity"]["delta_pts"] == 1.0


def test_execute_recipe_sets_and_clears_planned_service_pause(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    recipe_path = tmp_path / "recipes" / "r.yaml"
    recipe_path.parent.mkdir(parents=True)
    recipe_path.write_text("name: r\n", encoding="utf-8")

    spec = RecipeSpec(
        name="r-demo",
        path=recipe_path,
        version=1,
        publish=False,
        licence="mit",
        base={"hf_repo": "org/base"},
        data={"eval_enabled": True},
        dpo={"lr": 3e-6},
        sft=None,
        gates=[],
    )

    observed_pause: dict[str, Any] = {}

    def fake_stage(name: str):
        def _handler(_spec: RecipeSpec, _cfg: GymConfig, run_dir: Path, _dry_run: bool) -> dict[str, Any]:
            ps = json.loads((run_dir / "pipeline_state.json").read_text(encoding="utf-8"))
            observed_pause[name] = ps.get("planned_service_pause")
            if name == "prepare_data":
                return {"status": "done", "metrics": {"rows": 1234}}
            if name == "quantize":
                return {"status": "done", "metric_label": "ppl", "metric_value": 10.78}
            return {"status": "done", "done": 1, "total": 1, "unit": "run"}

        return _handler

    handlers = {s: fake_stage(s) for s in spec.stages()}
    final = execute_recipe(spec, cfg, dry_run=False, handlers=handlers)

    assert observed_pause["prepare_data"] is None
    assert observed_pause["train_dpo"] == "business_model"
    assert observed_pause["quantize"] == "business_model"
    assert observed_pause["eval"] == "business_model"
    assert observed_pause["gate"] is None
    assert final["planned_service_pause"] is None
    assert final["status"] == "done"
    assert final["status_reason"] == "completed"
    assert final["dataset_rows"] == 1234
