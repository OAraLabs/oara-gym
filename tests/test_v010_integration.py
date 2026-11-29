"""v0.1.0 end-to-end tests: tokenizer safety guard, SFT trainer, recipe runner, unified status telemetry, and live Beacon smoke."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from oara_gym.cli import main as cli_main
from oara_gym.config import ControlServiceConfig, GymConfig, ServiceConfig
from oara_gym.control import create_control_app
from oara_gym.dpo import train_dpo
from oara_gym.promote import LocalModelPlanner
from oara_gym.runner import execute_recipe, load_recipe
from oara_gym.server import create_status_app, snapshot_runs
from oara_gym.sft import SFTConfig, TokenizedExample, main as sft_main, prepare_sft_examples, run_sft_training


class _MockSFTBackend:
    def __init__(self) -> None:
        self.loaded = False
        self.step_calls = 0
        self.saved_ckpts: list[Path] = []
        self.restored_ckpts: list[Path] = []
        self.saved_adapters: list[Path] = []

    def load(self, max_seq: int) -> None:
        self.loaded = True

    def forward_backward_example(self, example: TokenizedExample, scale: float) -> dict[str, float]:
        return {"loss": max(0.2, 1.5 - 0.1 * self.step_calls), "n_tokens": float(len(example.input_ids))}

    def eval_example(self, example: TokenizedExample) -> dict[str, float]:
        return {"loss": max(0.25, 1.4 - 0.1 * self.step_calls), "n_tokens": float(len(example.input_ids))}

    def step(self, lr: float) -> float:
        self.step_calls += 1
        return 2.5

    def zero_grad(self) -> None:
        pass

    def save_checkpoint(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "ckpt.marker").write_text("ok", encoding="utf-8")
        self.saved_ckpts.append(d)

    def restore_checkpoint(self, d: Path) -> None:
        self.restored_ckpts.append(d)

    def save_adapter(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")
        self.saved_adapters.append(d)

    def peak_memory_gb(self) -> float | None:
        return 11.2


def _make_cfg(tmp_path: Path, recipes_dir: Path | None = None) -> GymConfig:
    return GymConfig(
        prometheus_url="http://127.0.0.1:8005",
        work_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        control_dir=tmp_path / "control",
        recipes_dir=recipes_dir or (tmp_path / "recipes"),
        status_service=ServiceConfig(host="127.0.0.1", port=18097, token_env="TEST_V010_READ_TOK"),
        control_service=ControlServiceConfig(
            enabled=True,
            host="127.0.0.1",
            port=18098,
            token_env="TEST_V010_CTRL_TOK",
            intent_ttl_s=120,
            min_interval_s=0,
            max_per_day=10,
        ),
    )


def _write_dpo_pair_jsonl(path: Path) -> None:
    row = {
        "id": "pair-1",
        "schema": "dpo-pair/1",
        "source": "systemcheck-dpo",
        "area": "instruction-authority",
        "licence": "permissive",
        "max_derived": False,
        "messages": [{"role": "user", "content": "check status"}],
        "chosen": {"role": "assistant", "content": "status is ok"},
        "rejected": {"role": "assistant", "content": "wrong answer"},
        "rendered": {
            "prompt_text": "user: check status\nassistant: ",
            "chosen_text": "user: check status\nassistant: status is ok",
            "chosen_loss_spans_char": [[31, 43]],
            "rejected_text": "user: check status\nassistant: wrong answer",
            "rejected_loss_spans_char": [[31, 43]],
            "prompt_tokens": 8,
            "chosen_tokens": 4,
            "rejected_tokens": 4,
            "max_tokens": 12,
        },
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Mandatory --tokenizer-dir safety guard (DPO & SFT)
# ---------------------------------------------------------------------------


def test_train_dpo_rejects_missing_tokenizer_dir_outside_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "dpo.jsonl"
    _write_dpo_pair_jsonl(data)
    out = tmp_path / "out-dpo"

    # Dry-run without --tokenizer-dir is allowed
    assert train_dpo.main(["--data", str(data), "--out", str(out), "--dry-run"]) == 0
    capsys.readouterr()

    # Live run without --tokenizer-dir MUST hard-fail with exit code 2
    rc = train_dpo.main(["--data", str(data), "--base-model", "org/base", "--out", str(out)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "--tokenizer-dir is required" in err


def test_train_sft_rejects_missing_tokenizer_dir_outside_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "sft.jsonl"
    data.write_text(
        json.dumps({"id": "s1", "prompt": "Say hi: ", "completion": "Hello!"}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out-sft"

    assert sft_main(["--data", str(data), "--out", str(out), "--dry-run"]) == 0
    capsys.readouterr()

    rc = sft_main(["--data", str(data), "--base-model", "org/base", "--out", str(out)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "--tokenizer-dir is required" in err


# ---------------------------------------------------------------------------
# 2. Standalone SFT trainer loop + checkpoint/resume + CLI
# ---------------------------------------------------------------------------


def test_sft_training_loop_checkpoint_resume_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "sft-train.jsonl"
    rows = [{"id": f"ex-{i}", "prompt": f"Task {i}: ", "completion": f"Done {i}"} for i in range(8)]
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    train_ex, counts = prepare_sft_examples(rows, encoder=None, max_seq=2048)
    assert counts["kept"] == 8
    val_ex = train_ex[:2]

    out = tmp_path / "runs" / "sft-demo"
    cfg = SFTConfig(
        base_model="org/demo-base",
        grad_accum=2,
        epochs=1,
        eval_every=2,
        save_every_steps=2,
        min_free_gib=0.0,
    )
    backend = _MockSFTBackend()
    manifest = run_sft_training(cfg, train_ex, val_ex, backend, out, data_path=data)

    assert manifest["status"] == "done"
    assert manifest["trainer"] == "train_sft.py"
    assert manifest["steps_completed"] == 4
    assert len(manifest["val_history"]) == 2
    assert (out / "adapter" / "adapter_config.json").is_file()
    assert (out / "run_state.json").is_file()
    assert (out / "train-log.jsonl").is_file()
    assert (out / "logs" / "metrics.jsonl").is_file()

    # Resume path restores checkpoint cleanly
    backend2 = _MockSFTBackend()
    (out / "state.json").write_text(json.dumps({"step": 2, "total_steps": 4}), encoding="utf-8")
    manifest2 = run_sft_training(cfg, train_ex, val_ex, backend2, out, data_path=data, resume=True)
    assert len(backend2.restored_ckpts) == 1
    assert manifest2["steps_completed"] == 4

    # CLI train-sft --dry-run
    capsys.readouterr()
    assert cli_main(["train-sft", "--data", str(data), "--out", str(out), "--dry-run"]) == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["mode"] == "dry-run"
    assert out_json["trainer"] == "train_sft.py"


# ---------------------------------------------------------------------------
# 3. Recipe stage execution + unified pipeline_state.json + Beacon /v1/status
# ---------------------------------------------------------------------------


def test_execute_recipe_writes_pipeline_state_and_enriches_status_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipes_dir = tmp_path / "recipes"
    recipes_dir.mkdir()
    train_f = tmp_path / "train.jsonl"
    _write_dpo_pair_jsonl(train_f)

    (recipes_dir / "full.yaml").write_text(
        f"""
version: 1
name: cand-v1
base:
  hf_repo: org/demo-9b
data:
  train_path: {train_f}
sft:
  epochs: 1
dpo:
  beta: 0.1
gates:
  - metric: tool_acc
    min_value: 0.8
""",
        encoding="utf-8",
    )

    cfg = _make_cfg(tmp_path, recipes_dir)
    monkeypatch.setenv("TEST_V010_READ_TOK", "read-tok")

    # Seed an active production champion symlink in models_dir
    cfg.models_dir.mkdir(parents=True)
    champ = cfg.models_dir / "champ-v0.gguf"
    champ.write_bytes(b"gguf-v0")
    (cfg.models_dir / "active.gguf").symlink_to(champ)

    # Seed candidate scores so gate stage passes and writes cand-v1.gate.json
    run_dir = cfg.runs_dir / "cand-v1"
    run_dir.mkdir(parents=True)
    (run_dir / "scores.json").write_text(json.dumps({"tool_acc": [1, 1, 1, 1, 1]}), encoding="utf-8")

    spec = load_recipe("full", recipes_dir)
    called: list[str] = []

    def _fake_sft(sp: Any, c: GymConfig, rd: Path, dry: bool) -> dict[str, Any]:
        called.append("train_sft")
        return {"status": "done", "detail": "mock sft ok"}

    def _fake_dpo(sp: Any, c: GymConfig, rd: Path, dry: bool) -> dict[str, Any]:
        called.append("train_dpo")
        (rd / "train-log.jsonl").write_text(
            json.dumps({
                "step": 10,
                "grad_norm": 3.4,
                "dpo_loss": 0.41,
                "reward_chosen": -0.05,
                "reward_rejected": -1.12,
                "margin": 1.07,
                "acc": 0.84,
                "peak_mem_gb": 13.2,
            }) + "\n",
            encoding="utf-8",
        )
        (rd / "run_state.json").write_text(
            json.dumps({
                "schedule": {"total_steps": 10},
                "progress": {"step": 10, "total_steps": 10, "epoch": 1.0, "epochs": 1},
                "val_history": [{"step": 10, "val_loss": 0.39, "val_acc": 0.81}],
            }),
            encoding="utf-8",
        )
        return {"status": "done", "detail": "mock dpo ok"}

    state = execute_recipe(spec, cfg, handlers={"train_sft": _fake_sft, "train_dpo": _fake_dpo})
    assert state["status"] == "done"
    assert called == ["train_sft", "train_dpo"]
    assert (run_dir / "pipeline_state.json").is_file()
    assert (run_dir / "data" / "dataset-manifest.json").is_file()
    assert (cfg.models_dir / "cand-v1.gate.json").is_file()

    # Check /v1/status surfaces champion, stages, and DPO health signals (counts-only)
    app = create_status_app(cfg)
    client = TestClient(app)
    resp = client.get("/v1/status", headers={"Authorization": "Bearer read-tok"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["champion"] == "champ-v0.gguf"
    active = body["active_run"]
    assert active["run"] == "cand-v1"
    assert active["status"] == "done"
    assert [s["name"] for s in active["stages"]] == [
        "harvest",
        "prepare_data",
        "train_sft",
        "train_dpo",
        "quantize",
        "gate",
    ]
    assert active["health"]["grad_health"] == "ok"
    assert active["health"]["grad_norm"] == 3.4
    assert active["health"]["latest_val_acc"] == 0.81
    assert active["health"]["margin"] == 1.07

    # Fail-closed check: a failing stage stops remaining stages
    def _boom(sp: Any, c: GymConfig, rd: Path, dry: bool) -> dict[str, Any]:
        raise RuntimeError("simulated trainer OOM")

    fail_state = execute_recipe(spec, cfg, only_stages=["train_sft", "train_dpo"], handlers={"train_sft": _boom})
    assert fail_state["status"] == "failed"
    by_name = {s["name"]: s for s in fail_state["stages"]}
    assert by_name["train_sft"]["status"] == "failed"
    assert by_name["train_dpo"]["status"] == "pending"


# ---------------------------------------------------------------------------
# 4. Live Status + Control (LocalModelPlanner) Beacon protocol smoke test
# ---------------------------------------------------------------------------


def test_live_beacon_status_and_control_promote_rollback_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    monkeypatch.setenv("TEST_V010_READ_TOK", "r-tok")
    monkeypatch.setenv("TEST_V010_CTRL_TOK", "c-tok")

    cfg.control_dir.mkdir(parents=True)
    (cfg.control_dir / "ENABLED").write_text("1\n", encoding="utf-8")
    cands_dir = cfg.models_dir / "candidates"
    cands_dir.mkdir(parents=True)

    # Create v1 (gated) and v2 (gated) GGUFs in models/candidates/
    for slug in ("model-v1", "model-v2"):
        gguf = cands_dir / f"{slug}.gguf"
        gguf.write_bytes(f"gguf-{slug}".encode())
        gguf.with_suffix(".gate.json").write_text(json.dumps({"passed": True}), encoding="utf-8")

    status_client = TestClient(create_status_app(cfg))
    control_client = TestClient(create_control_app(cfg, planner=LocalModelPlanner(cfg)))

    r_hdr = {"Authorization": "Bearer r-tok"}
    c_hdr = {"Authorization": "Bearer c-tok"}

    # 1. Discovery manifest
    man = status_client.get("/integration/manifest", headers=r_hdr)
    assert man.status_code == 200
    assert set(man.json()["capabilities"]) >= {"status", "dpo", "sft", "gates", "control"}

    # 2. Control capabilities
    caps = control_client.get("/v1/capabilities", headers=c_hdr)
    assert caps.status_code == 200
    assert caps.json() == {"promote": True, "rollback": True, "candidates": ["model-v1.gguf", "model-v2.gguf"]}

    # 3. Promote model-v1 via Beacon plan -> apply -> poll ops
    p1 = control_client.post("/v1/promote/plan", json={"candidate": "model-v1.gguf"}, headers=c_hdr)
    assert p1.status_code == 200
    plan1 = p1.json()
    a1 = control_client.post(
        "/v1/apply",
        json={"plan_id": plan1["plan_id"], "plan_hash": plan1["plan_hash"]},
        headers=c_hdr,
    )
    assert a1.status_code == 200
    op1 = control_client.get(f"/v1/ops/{a1.json()['op_id']}", headers=c_hdr).json()
    assert op1["status"] == "done"
    assert status_client.get("/v1/status", headers=r_hdr).json()["champion"] == "model-v1.gguf"

    # 4. Promote model-v2, then rollback to model-v1
    p2 = control_client.post("/v1/promote/plan", json={"candidate": "model-v2.gguf"}, headers=c_hdr).json()
    assert (
        control_client.post(
            "/v1/apply",
            json={"plan_id": p2["plan_id"], "plan_hash": p2["plan_hash"]},
            headers=c_hdr,
        ).status_code
        == 200
    )
    assert status_client.get("/v1/status", headers=r_hdr).json()["champion"] == "model-v2.gguf"

    pr = control_client.post("/v1/rollback/plan", json={}, headers=c_hdr).json()
    assert (
        control_client.post(
            "/v1/apply",
            json={"plan_id": pr["plan_id"], "plan_hash": pr["plan_hash"]},
            headers=c_hdr,
        ).status_code
        == 200
    )
    assert status_client.get("/v1/status", headers=r_hdr).json()["champion"] == "model-v1.gguf"
