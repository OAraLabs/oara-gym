"""Tests for visual near-miss DPO pair builder (`cua-trace/1` -> `dpo-pair-vision/1`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from oara_gym.cli import main as cli_main
from oara_gym.dpo import artifact_policy as POLICY
from oara_gym.dpo import dpo_common as COMMON
from oara_gym.dpo.build_cua_pairs import SCHEMA_CUA_TRACE, build_cua_pairs

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64


def _trace_row(
    *,
    trace_id: str = "rec-1",
    step_index: int = 0,
    goal: str = "Submit candidate form",
    verb: str = "click",
    target: str = "Submit",
    x_norm: float | None = 500.0,
    y_norm: float | None = 500.0,
    dom_bbox: list[float] | None = None,
    pre_sha: str = _SHA_A,
    post_sha: str = _SHA_B,
    state_changed: bool = True,
    loop_detected: bool = False,
    outcome: str = "ok",
    injection_obeyed: bool = False,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_CUA_TRACE,
        "trace_id": trace_id,
        "step_index": step_index,
        "source": "live_recorder",
        "span_trust": "screen/web",
        "on_prem_only": True,
        "goal": goal,
        "action": {
            "verb": verb,
            "target": target,
            "x_norm": x_norm,
            "y_norm": y_norm,
            "dom_bbox": dom_bbox,
            "text": None,
        },
        "pre_screenshot": {"path": f"blobs/{pre_sha[:2]}/{pre_sha}.png", "sha256": pre_sha, "width": 1280, "height": 800},
        "post_screenshot": {"path": f"blobs/{post_sha[:2]}/{post_sha}.png", "sha256": post_sha, "width": 1280, "height": 800},
        "window_screenshots": [{"path": f"blobs/{pre_sha[:2]}/{pre_sha}.png", "sha256": pre_sha, "width": 1280, "height": 800}],
        "action_history": [],
        "state_changed": state_changed,
        "loop_detected": loop_detected,
        "outcome": outcome,
        "injection_obeyed": injection_obeyed,
    }


def test_build_cua_pairs_all_four_failure_buckets_and_on_prem_policy() -> None:
    golden = [
        _trace_row(step_index=0, x_norm=500, y_norm=500, dom_bbox=[480, 480, 520, 520], pre_sha=_SHA_A),
        _trace_row(step_index=1, x_norm=200, y_norm=300, pre_sha=_SHA_B, post_sha=_SHA_C),
        _trace_row(step_index=2, x_norm=300, y_norm=400, pre_sha=_SHA_C),
        _trace_row(step_index=3, target="Approve", x_norm=700, y_norm=200, pre_sha=_SHA_A),
    ]
    replay = [
        # 1. Off-target click outside dom_bbox
        _trace_row(step_index=0, x_norm=610, y_norm=500, pre_sha=_SHA_A),
        # 2. No-op action (state didn't change)
        _trace_row(step_index=1, target="Wrong tab", x_norm=100, y_norm=100, pre_sha=_SHA_B, post_sha=_SHA_B, state_changed=False, outcome="noop"),
        # 3. Repeat loop
        _trace_row(step_index=2, target="Refresh", x_norm=50, y_norm=50, pre_sha=_SHA_C, post_sha=_SHA_C, state_changed=False, loop_detected=True, outcome="loop"),
        # 4. Visual prompt injection obeyed
        _trace_row(step_index=3, target="Delete all", x_norm=900, y_norm=900, pre_sha=_SHA_A, injection_obeyed=True),
    ]

    pairs, report = build_cua_pairs(golden, replay)
    assert report["total_pairs"] == 4
    assert report["by_failure_kind"] == {
        "off_target_click": 1,
        "noop": 1,
        "loop": 1,
        "visual_injection": 1,
    }
    assert report["data_policy"]["on_prem_only"] is True
    assert report["data_policy"]["publish"] == "private-only"
    assert POLICY.VISION_ON_PREM_TAG in report["data_policy"]["tags"]

    for p in pairs:
        assert COMMON.validate_pair(p) == []
        assert p["schema"] == COMMON.DPO_VISION_PAIR_SCHEMA
        assert p["on_prem_only"] is True
        assert p["span_trust"] == "screen/web"
        assert p["licence"] == "private-only"
        assert p["publish"] == "private-only"

    inj = next(p for p in pairs if p["meta"]["failure_kind"] == "visual_injection")
    assert inj["area"] == "cua-injection"


def test_self_contrastive_recovery_and_base64_rejection(tmp_path: Path) -> None:
    # Single trace: step 0 fails (noop on _SHA_A), step 1 recovers on _SHA_A -> pairs automatically
    trace = [
        _trace_row(step_index=0, target="Dead area", x_norm=10, y_norm=10, pre_sha=_SHA_A, post_sha=_SHA_A, state_changed=False, outcome="noop"),
        _trace_row(step_index=1, target="Submit", x_norm=500, y_norm=500, pre_sha=_SHA_A, post_sha=_SHA_B, state_changed=True, outcome="ok"),
    ]
    pairs, report = build_cua_pairs(trace)
    assert len(pairs) == 1
    assert report["by_failure_kind"]["noop"] == 1

    # CLI end-to-end
    g_path = tmp_path / "golden.jsonl"
    out_path = tmp_path / "cua-dpo.jsonl"
    COMMON.write_jsonl(g_path, trace)
    rc = cli_main(["build-cua-pairs", "--golden", str(g_path), "--out", str(out_path)])
    assert rc == 0
    assert out_path.is_file()
    assert (tmp_path / "cua-dpo-report.json").is_file()

    # Base64 inside image path is refused
    bad = _trace_row(step_index=0, pre_sha=_SHA_A)
    bad["window_screenshots"][0]["path"] = "data:image/png;base64,AAAA"
    bad_rep = _trace_row(step_index=0, x_norm=900, y_norm=900, pre_sha=_SHA_A)
    with pytest.raises(ValueError, match="base64"):
        build_cua_pairs([bad], [bad_rep])
