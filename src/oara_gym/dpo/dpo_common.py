#!/usr/bin/env python3
"""Shared DPO pair schema, validation, leak-gate, and student-template rendering.

Stdlib-only at import time (lazy-loads ``render.py`` and ``artifact_policy.py``
from this directory when rendering or provenance tagging is requested).

Canonical DPO pair schema (``dpo-pair/1``):

    {
      "id": "unique-pair-id",
      "schema": "dpo-pair/1",
      "source": "systemcheck-dpo | when2call-dpo | prom-authority-dpo | ...",
      "area": "instruction-authority | tool-choice | ask-vs-act | long-horizon | anchor",
      "licence": "permissive | share-alike | private-only",
      "max_derived": false,
      "messages": [ ... ],          # prompt turns (system / user / assistant / tool)
      "tools": [ ... ],             # optional OpenAI-shape tool definitions
      "chosen": { "role": "assistant", ... },
      "rejected": { "role": "assistant", ... },
      "meta": { ... }
    }

Rendered DPO pair schema (adds ``rendered`` block produced by ``render.py``):

    "rendered": {
      "prompt_text": "...",
      "chosen_text": "...",
      "chosen_loss_spans_char": [[a, b]],
      "chosen_loss_spans_tok": [[a, b]],
      "rejected_text": "...",
      "rejected_loss_spans_char": [[a, b]],
      "rejected_loss_spans_tok": [[a, b]],
      "prompt_tokens": int,
      "chosen_tokens": int,
      "rejected_tokens": int,
      "max_tokens": int,
      "tokenize": "segments",
      "boundary_stable": bool
    }
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
DPO_PAIR_SCHEMA = "dpo-pair/1"
DPO_VISION_PAIR_SCHEMA = "dpo-pair-vision/1"
DPO_REPORT_SCHEMA = "distill-dpo-report/1"
DPO_MANIFEST_SCHEMA = "distill-dpo-train-manifest/1"

VALID_AREAS = frozenset({
    "instruction-authority",
    "tool-choice",
    "ask-vs-act",
    "long-horizon",
    "anchor",
    "cua-grounding",
    "cua-injection",
})
VALID_LICENCES = frozenset({"permissive", "share-alike", "private-only", "public-domain"})
WS_RE = re.compile(r"\s+")


def _load_sibling(name: str) -> Any:
    mod_name = f"_distill_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = HERE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load sibling module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_render() -> Any:
    return _load_sibling("render")


def load_artifact_policy() -> Any:
    return _load_sibling("artifact_policy")


def normalize_text(text: str) -> str:
    return WS_RE.sub(" ", (text or "").strip()).lower()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object")
            rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def normalize_tool_call(tc: dict[str, Any], index: int = 0) -> dict[str, Any]:
    """Normalize a tool call into canonical OpenAI function-call shape."""
    if "function" in tc and isinstance(tc["function"], dict):
        fn = tc["function"]
        name = str(fn.get("name") or "").strip()
        args = fn.get("arguments", {})
    else:
        name = str(tc.get("name") or "").strip()
        args = tc.get("arguments", tc.get("parameters", {}))
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False, sort_keys=True)
    return {
        "id": str(tc.get("id") or f"call_{index + 1}"),
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def normalize_assistant_turn(turn: Any) -> dict[str, Any]:
    """Coerce a string, dict, or 1-element message list into one assistant message."""
    if isinstance(turn, list):
        if len(turn) != 1 or not isinstance(turn[0], dict):
            raise ValueError("assistant turn list must contain exactly one message dict")
        turn = turn[0]
    if isinstance(turn, str):
        return {"role": "assistant", "content": turn}
    if not isinstance(turn, dict):
        raise ValueError(f"unsupported assistant turn type: {type(turn).__name__}")
    msg: dict[str, Any] = {"role": "assistant"}
    content = turn.get("content")
    msg["content"] = "" if content is None else str(content)
    raw_calls = turn.get("tool_calls")
    if raw_calls:
        if not isinstance(raw_calls, list):
            raise ValueError("tool_calls must be a list")
        msg["tool_calls"] = [
            normalize_tool_call(tc, i) for i, tc in enumerate(raw_calls) if isinstance(tc, dict)
        ]
    return msg


def assistant_signature(msg: dict[str, Any]) -> str:
    """Canonical fingerprint used to verify chosen != rejected."""
    content = normalize_text(str(msg.get("content") or ""))
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict):
            calls.append((str(fn.get("name") or "").strip(), str(fn.get("arguments") or "").strip()))
    return json.dumps({"c": content, "t": calls}, sort_keys=True, ensure_ascii=False)


def assistant_has_tool_call(msg: dict[str, Any]) -> bool:
    return bool(msg.get("tool_calls"))


def user_fingerprints(messages: list[dict[str, Any]]) -> set[str]:
    """Normalized SHA-256 digests of every user prompt in *messages*."""
    out: set[str] = set()
    for m in messages:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if not isinstance(c, str):
            continue
        norm = normalize_text(c)
        if len(norm) >= 12:
            out.add(sha256_text(norm))
    return out


def load_eval_fingerprints(paths: Iterable[Path]) -> set[str]:
    """Collect normalized user-turn fingerprints from held-out eval JSONL files.

    Supports Prometheus eval rows (``messages``, ``prompt``, ``query``,
    ``user_message``, ``task``, ``question``) so any overlap with a held-out
    benchmark is rejected cleanly.
    """
    fps: set[str] = set()
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"eval-disjoint file does not exist: {p}")
        for row in read_jsonl(p):
            msgs = row.get("messages")
            if isinstance(msgs, list):
                fps.update(user_fingerprints(msgs))
            for key in ("prompt", "query", "user_message", "task", "question", "instruction"):
                val = row.get(key)
                if isinstance(val, str):
                    norm = normalize_text(val)
                    if len(norm) >= 12:
                        fps.add(sha256_text(norm))
    return fps


def pair_overlaps_eval(pair: dict[str, Any], eval_fps: set[str]) -> bool:
    if not eval_fps:
        return False
    return bool(user_fingerprints(pair.get("messages") or []) & eval_fps)


def validate_pair(pair: dict[str, Any]) -> list[str]:
    """Return a list of schema/integrity problems (empty list = valid)."""
    errs: list[str] = []
    schema = pair.get("schema")
    if schema not in (DPO_PAIR_SCHEMA, DPO_VISION_PAIR_SCHEMA):
        errs.append(f"schema must be {DPO_PAIR_SCHEMA!r} or {DPO_VISION_PAIR_SCHEMA!r}")
    if schema == DPO_VISION_PAIR_SCHEMA:
        imgs = pair.get("images")
        if not isinstance(imgs, list) or not imgs:
            errs.append("vision pair requires non-empty images list")
        else:
            for img in imgs:
                if not isinstance(img, dict) or not isinstance(img.get("path"), str) or not img.get("path"):
                    errs.append("vision image entry requires non-empty path")
                    break
                if "data:image/" in img["path"] or ";base64," in img["path"]:
                    errs.append("vision image path must be content-addressed path, never base64")
                    break
                sha = img.get("sha256")
                if not isinstance(sha, str) or len(sha) != 64:
                    errs.append("vision image entry requires 64-hex sha256")
                    break
        if pair.get("span_trust") != "screen/web":
            errs.append("vision pair must declare span_trust='screen/web'")
        if pair.get("on_prem_only") is not True:
            errs.append("vision pair must declare on_prem_only=True")
    if not pair.get("id") or not isinstance(pair["id"], str):
        errs.append("missing string id")
    if not pair.get("source") or not isinstance(pair["source"], str):
        errs.append("missing string source")
    if pair.get("area") not in VALID_AREAS:
        errs.append(f"unknown area {pair.get('area')!r}")
    if pair.get("licence") not in VALID_LICENCES:
        errs.append(f"unknown licence {pair.get('licence')!r}")
    if not isinstance(pair.get("max_derived"), bool):
        errs.append("max_derived must be a bool")

    msgs = pair.get("messages")
    if not isinstance(msgs, list) or not msgs:
        errs.append("messages must be a non-empty list")
    else:
        has_user = any(isinstance(m, dict) and m.get("role") == "user" for m in msgs)
        if not has_user:
            errs.append("messages must include at least one user turn")

    for side in ("chosen", "rejected"):
        turn = pair.get(side)
        if not isinstance(turn, dict) or turn.get("role") != "assistant":
            errs.append(f"{side} must be an assistant message dict")
            continue
        has_content = bool(str(turn.get("content") or "").strip())
        has_calls = bool(turn.get("tool_calls"))
        if not has_content and not has_calls:
            errs.append(f"{side} has neither content nor tool_calls")
        for tc in turn.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict) or not str(fn.get("name") or "").strip():
                errs.append(f"{side} contains a tool_call with missing function.name")

    if not errs:
        if assistant_signature(pair["chosen"]) == assistant_signature(pair["rejected"]):
            errs.append("chosen and rejected are identical")

    return errs


def render_pair(
    student: Any,
    pair: dict[str, Any],
    *,
    budget: int | None = None,
    template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Render *pair* with ``render.py`` so chosen and rejected share one exact prompt prefix.

    Returns a shallow copy of *pair* with a populated ``rendered`` dict, or
    ``None`` when *budget* is set and the shortest prompt + completion exceeds it.
    """
    rnd = load_render()
    messages = list(pair["messages"])
    tools = pair.get("tools") or None
    chosen = pair["chosen"]
    rejected = pair["rejected"]

    if budget is not None:
        # Fit using the longer of chosen / rejected so both share identical kept messages.
        r_c = rnd.render_example(student, messages + [chosen], tools, template_kwargs, check_boundary=False)
        r_r = rnd.render_example(student, messages + [rejected], tools, template_kwargs, check_boundary=False)
        if max(r_c.n_tokens, r_r.n_tokens) > budget:
            longer = chosen if r_c.n_tokens >= r_r.n_tokens else rejected
            fit = rnd.fit_to_budget(student, messages + [longer], tools, budget, template_kwargs)
            if fit is None:
                return None
            messages = fit.messages[:-1]

    rc = rnd.render_example(student, messages + [chosen], tools, template_kwargs, check_boundary=True)
    rr = rnd.render_example(student, messages + [rejected], tools, template_kwargs, check_boundary=True)
    if budget is not None and max(rc.n_tokens, rr.n_tokens) > budget:
        return None
    if rc.prompt_tokens != rr.prompt_tokens:
        raise ValueError(
            f"pair {pair.get('id')}: prompt token mismatch between chosen ({rc.prompt_tokens}) "
            f"and rejected ({rr.prompt_tokens})"
        )

    c_start, _c_end = rc.loss_char_spans[0]
    r_start, _r_end = rr.loss_char_spans[0]
    prompt_text = rc.text[:c_start]
    if rr.text[:r_start] != prompt_text:
        raise ValueError(f"pair {pair.get('id')}: rendered prompt prefix differs between chosen and rejected")

    out = dict(pair)
    out["messages"] = messages
    out["rendered"] = {
        "prompt_text": prompt_text,
        "chosen_text": rc.text,
        "chosen_loss_spans_char": [list(s) for s in rc.loss_char_spans],
        "chosen_loss_spans_tok": [list(s) for s in rc.loss_token_spans],
        "rejected_text": rr.text,
        "rejected_loss_spans_char": [list(s) for s in rr.loss_char_spans],
        "rejected_loss_spans_tok": [list(s) for s in rr.loss_token_spans],
        "prompt_tokens": rc.prompt_tokens,
        "chosen_tokens": rc.n_tokens - rc.prompt_tokens,
        "rejected_tokens": rr.n_tokens - rr.prompt_tokens,
        "max_tokens": max(rc.n_tokens, rr.n_tokens),
        "tokenize": "segments",
        "boundary_stable": bool(rc.boundary_stable and rr.boundary_stable),
    }
    return out
