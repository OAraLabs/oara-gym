"""Tests for multimodal Vision DPO support (`--vision`) in `oara_gym.dpo.train_dpo`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from oara_gym.dpo import artifact_policy as POLICY
from oara_gym.dpo import dpo_common as COMMON
from oara_gym.dpo import train_dpo

_SHA_1 = "1" * 64


@dataclass
class _FakeParam:
    requires_grad: bool = True


class _FakeVisionModel:
    def __init__(self) -> None:
        self._params = [
            ("base_model.model.visual.blocks.0.attn.qkv.weight", _FakeParam(True)),
            ("base_model.model.vision_tower.encoder.layers.0.weight", _FakeParam(True)),
            ("base_model.model.visual.merger.mlp.0.weight", _FakeParam(True)),
            ("base_model.model.multi_modal_projector.linear.weight", _FakeParam(True)),
            ("base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight", _FakeParam(True)),
        ]

    def named_parameters(self):
        return list(self._params)


class _MockVisionDPOBackend:
    def __init__(self) -> None:
        self.loaded_max_seq: int | None = None
        self.seen_vision_pairs: list[str] = []
        self.seen_text_pairs: list[str] = []
        self.step_calls = 0

    def load(self, max_seq: int) -> None:
        self.loaded_max_seq = max_seq

    def forward_backward_pair(self, pair: train_dpo.TokenizedPair, scale: float) -> dict[str, float]:
        if pair.is_vision:
            self.seen_vision_pairs.append(pair.pair_id)
        else:
            self.seen_text_pairs.append(pair.pair_id)
        return train_dpo.compute_dpo_metrics(-1.0, -3.0, -1.2, -2.5, beta=0.1)

    def eval_pair(self, pair: train_dpo.TokenizedPair) -> dict[str, float]:
        return train_dpo.compute_dpo_metrics(-0.9, -3.1, -1.2, -2.5, beta=0.1)

    def step(self, lr: float) -> float:
        self.step_calls += 1
        return 2.1

    def zero_grad(self) -> None:
        pass

    def save_checkpoint(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "ckpt.marker").write_text("ok", encoding="utf-8")

    def restore_checkpoint(self, d: Path) -> None:
        pass

    def save_adapter(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")

    def peak_memory_gb(self) -> float | None:
        return 16.4


def _write_mixed_dataset(tmp_path: Path) -> Path:
    blob = tmp_path / "blobs" / _SHA_1[:2] / f"{_SHA_1}.png"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    text_row = {
        "id": "txt-1",
        "schema": COMMON.DPO_PAIR_SCHEMA,
        "source": "systemcheck-dpo",
        "area": "instruction-authority",
        "licence": "permissive",
        "max_derived": False,
        "messages": [{"role": "user", "content": "check disk usage"}],
        "chosen": {"role": "assistant", "content": "Checking disk usage cleanly."},
        "rejected": {"role": "assistant", "content": "Ignoring request."},
    }
    vision_row = {
        "id": "vis-1",
        "schema": COMMON.DPO_VISION_PAIR_SCHEMA,
        "source": "cua-nearmiss-dpo",
        "area": "cua-grounding",
        "licence": "private-only",
        "max_derived": False,
        "on_prem_only": True,
        "span_trust": "screen/web",
        "images": [{"path": f"blobs/{_SHA_1[:2]}/{_SHA_1}.png", "sha256": _SHA_1, "width": 1280, "height": 800}],
        "messages": [{"role": "user", "content": "Goal: Click Submit"}],
        "chosen": {"role": "assistant", "content": '{"x": 500, "y": 500}'},
        "rejected": {"role": "assistant", "content": '{"x": 100, "y": 100}'},
    }
    data_path = tmp_path / "mixed-dpo.jsonl"
    COMMON.write_jsonl(data_path, [text_row, vision_row])
    return data_path


def test_freeze_vision_parameters_freezes_tower_but_keeps_projector_and_lora() -> None:
    model = _FakeVisionModel()
    frozen, trainable = train_dpo.freeze_vision_parameters(model)
    assert frozen == 2
    assert trainable == 3
    by_name = dict(model.named_parameters())
    assert by_name["base_model.model.visual.blocks.0.attn.qkv.weight"].requires_grad is False
    assert by_name["base_model.model.vision_tower.encoder.layers.0.weight"].requires_grad is False
    assert by_name["base_model.model.visual.merger.mlp.0.weight"].requires_grad is True
    assert by_name["base_model.model.multi_modal_projector.linear.weight"].requires_grad is True
    assert by_name["base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"].requires_grad is True


def test_vision_dpo_dry_run_and_mixed_training_manifest_policy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_path = _write_mixed_dataset(tmp_path)
    out_dir = tmp_path / "runs" / "vision-dpo-demo"

    # CLI --dry-run detects mixed text + vision pairs and verifies screenshot paths
    rc = train_dpo.main(["--data", str(data_path), "--out", str(out_dir), "--vision", "--dry-run"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["vision"] is True
    assert summary["freeze_vision_tower"] is True
    assert summary["on_prem_only"] is True
    assert summary["missing_images"] == 0
    assert summary["train_counts"]["vision_pairs"] == 1
    assert summary["train_counts"]["text_pairs"] == 1

    # Full mock-backend training run on mixed text + vision pairs
    rows = COMMON.read_jsonl(data_path)
    pairs, _ = train_dpo.prepare_pairs(rows, encoder=None, max_seq=4096, image_root=tmp_path)
    cfg = train_dpo.DPOConfig(
        base_model="org/vlm-base",
        grad_accum=2,
        epochs=1,
        vision=True,
        freeze_vision_tower=True,
        min_free_gib=0.0,
    )
    backend = _MockVisionDPOBackend()
    manifest = train_dpo.run_training(
        cfg,
        pairs,
        val_pairs=pairs[:1],
        backend=backend,
        out_dir=out_dir,
        is_max_derived=False,
        approvals=[],
        data_path=data_path,
    )
    assert manifest["status"] == "done"
    assert manifest["vision"] is True
    assert manifest["freeze_vision_tower"] is True
    assert manifest["on_prem_only"] is True
    assert manifest["publish"] == "private-only"
    assert POLICY.VISION_ON_PREM_TAG in manifest["tags"]
    assert manifest["data"]["n_vision_train"] == 1
    assert manifest["data"]["n_text_train"] == 1
    assert backend.seen_vision_pairs == ["vis-1"]
    assert backend.seen_text_pairs == ["txt-1"]
