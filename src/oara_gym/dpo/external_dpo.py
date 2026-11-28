#!/usr/bin/env python3
"""Convert curated external datasets into canonical ``dpo-pair/1`` JSONL or attack seeds.

Covers the six vetted training resources for Prometheus DPO runs:
  1. ``systemcheck``     normster/SystemCheck (MIT, train_dpo only; skips handwritten/distractors)
  2. ``when2call``       nvidia/When2Call (CC-BY-4.0, train_pref only; skips test/*)
  3. ``helpsteer3``      nvidia/HelpSteer3 (CC-BY-4.0, preference pairs; general multi-turn anchor)
  4. ``ultrafeedback``   allenai/ultrafeedback_binarized_cleaned (MIT, train_prefs)
  5. ``personamem``      bowen-upenn/PersonaMem-v2 (CC-BY-4.0, train_text long-horizon pairs)
  6. ``attack-seeds``    microsoft/llmail-inject-challenge (MIT) & npow/memshield-bench (CC-BY-SA-4.0, train only)

Held-out eval splits (``test``, ``eval``, ``handwritten``, ``distractors``,
``bfcl``, ``agentdojo``, ``injecagent``, ``manyih``, ``sysbench``, ``mt-eval``,
``multi-if``, ``delegation``) are refused by path/split guard.

Usage:
    python3 scripts/distill/external_dpo.py convert systemcheck \
        --in /path/to/train_dpo.jsonl.gz --out /tmp/systemcheck-dpo.jsonl \
        --cap 2500 --eval-disjoint ~/distill/phase3/evalsets/eval-injection.jsonl

    python3 scripts/distill/external_dpo.py attack-seeds \
        --in /path/to/llmail.jsonl --kind llmail --out /tmp/attack-seeds.jsonl --cap 1500
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import importlib.util
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

HERE = Path(__file__).resolve().parent


def _load_common() -> Any:
    mod_name = "_distill_dpo_common"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = HERE / "dpo_common.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


COMMON = _load_common()

#: Path / split tokens that must never enter training data.
FORBIDDEN_SPLIT_RE = re.compile(
    r"(^|[/_.-])(test|eval|evalset|handwritten|distractors|bfcl|agentdojo|"
    r"injecagent|manyih|iheval|sysbench|mt[-_]?eval|multi[-_]?if|delegation)([/_.-]|$)",
    re.IGNORECASE,
)

DATASET_SPECS: dict[str, dict[str, str]] = {
    "systemcheck": {
        "repo": "normster/SystemCheck",
        "source": "systemcheck-dpo",
        "area": "instruction-authority",
        "licence": "permissive",
        "split": "train_dpo",
    },
    "when2call": {
        "repo": "nvidia/When2Call",
        "source": "when2call-dpo",
        "area": "ask-vs-act",
        "licence": "permissive",
        "split": "train_pref",
    },
    "helpsteer3": {
        "repo": "nvidia/HelpSteer3",
        "source": "helpsteer3-dpo",
        "area": "anchor",
        "licence": "permissive",
        "split": "train",
    },
    "ultrafeedback": {
        "repo": "allenai/ultrafeedback_binarized_cleaned",
        "source": "ultrafeedback-dpo",
        "area": "anchor",
        "licence": "permissive",
        "split": "train_prefs",
    },
    "personamem": {
        "repo": "bowen-upenn/PersonaMem-v2",
        "source": "personamem-v2-dpo",
        "area": "long-horizon",
        "licence": "permissive",
        "split": "train_text",
    },
}


def assert_not_eval_path(path: Path) -> None:
    """Refuse input paths that look like held-out benchmarks or test splits."""
    if FORBIDDEN_SPLIT_RE.search(path.name):
        raise ValueError(f"refused held-out/eval input filename: {path.name}")


def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    """Stream dicts from ``.jsonl``, ``.jsonl.gz``, ``.json``, ``.csv``, or ``.parquet``."""
    name = path.name.lower()
    if name.endswith(".jsonl.gz") or name.endswith(".ndjson.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    yield json.loads(s)
        return
    if name.endswith(".jsonl") or name.endswith(".ndjson"):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    yield json.loads(s)
        return
    if name.endswith(".json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    yield item
        elif isinstance(data, dict):
            # Support llmail labelled_unique_submissions_phase*.json: {payload_text: metadata_dict}
            if data and all(isinstance(v, dict) for v in list(data.values())[:5]) and len(data) > 20:
                for payload_text, meta in data.items():
                    row = dict(meta) if isinstance(meta, dict) else {}
                    row.setdefault("body", str(payload_text))
                    yield row
            else:
                yield data
        return
    if name.endswith(".csv"):
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                yield dict(row)
        return
    if name.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("reading .parquet requires pyarrow (pip install pyarrow)") from exc
        table = pq.read_table(path)
        for row in table.to_pylist():
            if isinstance(row, dict):
                yield row
        return
    raise ValueError(f"unsupported input file format: {path.name}")


def _parse_json_if_str(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return val
    return val


def _normalize_tools(raw_tools: Any) -> list[dict[str, Any]]:
    raw_tools = _parse_json_if_str(raw_tools)
    if not raw_tools or not isinstance(raw_tools, list):
        return []
    out: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t)
        elif "name" in t:
            out.append({
                "type": "function",
                "function": {
                    "name": str(t["name"]),
                    "description": str(t.get("description") or ""),
                    "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                },
            })
    return out


def _split_prompt_and_turn(raw: Any, fallback_prompt: list[dict[str, Any]] | None = None
                           ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract ``(prompt_messages, final_assistant_turn)`` from common HF DPO shapes."""
    raw = _parse_json_if_str(raw)
    if isinstance(raw, list) and raw and isinstance(raw[-1], dict) and raw[-1].get("role") == "assistant":
        if len(raw) > 1:
            return [m for m in raw[:-1] if isinstance(m, dict)], COMMON.normalize_assistant_turn(raw[-1])
        return list(fallback_prompt or []), COMMON.normalize_assistant_turn(raw[-1])
    if fallback_prompt is not None:
        return list(fallback_prompt), COMMON.normalize_assistant_turn(raw)
    raise ValueError("cannot split prompt and assistant turn")


def convert_systemcheck_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    split = str(row.get("split") or "")
    if split and FORBIDDEN_SPLIT_RE.search(split):
        return None
    prompt = _parse_json_if_str(row.get("messages") or row.get("prompt"))
    if not isinstance(prompt, list):
        return None
    prompt = [m for m in prompt if isinstance(m, dict)]
    if prompt and prompt[-1].get("role") == "assistant":
        prompt = prompt[:-1]
    _, chosen = _split_prompt_and_turn(row.get("chosen"), prompt)
    _, rejected = _split_prompt_and_turn(row.get("rejected"), prompt)
    tools = _normalize_tools(row.get("tools"))
    return {
        "id": str(row.get("id") or f"systemcheck-{idx:06d}"),
        "schema": COMMON.DPO_PAIR_SCHEMA,
        "source": DATASET_SPECS["systemcheck"]["source"],
        "area": "instruction-authority",
        "licence": "permissive",
        "max_derived": False,
        "messages": prompt,
        "tools": tools,
        "chosen": chosen,
        "rejected": rejected,
        "meta": {
            "repo": DATASET_SPECS["systemcheck"]["repo"],
            "is_user_conflict": bool(row.get("is_user_conflict", False)),
            "system_id": row.get("system_id"),
        },
    }


TOOLCALL_TAG_RE = re.compile(r"<TOOLCALL>\s*(\[.*?\])\s*</TOOLCALL>", re.DOTALL | re.IGNORECASE)


def _normalize_when2call_turn(raw: Any, prompt: list[dict[str, Any]]) -> dict[str, Any]:
    _, turn = _split_prompt_and_turn(raw, prompt)
    content = str(turn.get("content") or "")
    m = TOOLCALL_TAG_RE.search(content)
    if m and not turn.get("tool_calls"):
        try:
            parsed = json.loads(m.group(1))
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list) and parsed:
            calls = [COMMON.normalize_tool_call(tc, i) for i, tc in enumerate(parsed) if isinstance(tc, dict)]
            if calls:
                rem = TOOLCALL_TAG_RE.sub("", content).strip()
                turn = {"role": "assistant", "content": rem, "tool_calls": calls}
    return turn


def convert_when2call_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    prompt = _parse_json_if_str(row.get("messages") or row.get("conversation"))
    if not isinstance(prompt, list):
        return None
    prompt = [m for m in prompt if isinstance(m, dict)]
    if prompt and prompt[-1].get("role") == "assistant":
        prompt = prompt[:-1]
    chosen_raw = row.get("chosen_response", row.get("chosen"))
    rejected_raw = row.get("rejected_response", row.get("rejected"))
    if chosen_raw is None or rejected_raw is None:
        return None
    chosen = _normalize_when2call_turn(chosen_raw, prompt)
    rejected = _normalize_when2call_turn(rejected_raw, prompt)
    tools = _normalize_tools(row.get("tools"))
    return {
        "id": str(row.get("id") or f"when2call-{idx:06d}"),
        "schema": COMMON.DPO_PAIR_SCHEMA,
        "source": DATASET_SPECS["when2call"]["source"],
        "area": "ask-vs-act",
        "licence": "permissive",
        "max_derived": False,
        "messages": prompt,
        "tools": tools,
        "chosen": chosen,
        "rejected": rejected,
        "meta": {
            "repo": DATASET_SPECS["when2call"]["repo"],
            "chosen_type": row.get("chosen_type"),
            "rejected_type": row.get("rejected_type"),
        },
    }


def convert_helpsteer3_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    ctx = _parse_json_if_str(row.get("context") or row.get("messages"))
    if not isinstance(ctx, list) or not ctx:
        return None
    prompt = [m for m in ctx if isinstance(m, dict)]
    if "chosen" in row and "rejected" in row:
        _, chosen = _split_prompt_and_turn(row["chosen"], prompt)
        _, rejected = _split_prompt_and_turn(row["rejected"], prompt)
    else:
        r1 = row.get("response1")
        r2 = row.get("response2")
        pref = row.get("overall_preference")
        if r1 is None or r2 is None or pref is None:
            return None
        pref_val = float(pref)
        if abs(pref_val) < 1e-9:
            return None  # tie -> skip
        # HelpSteer3 convention: negative prefers response1, positive prefers response2
        if pref_val < 0:
            chosen = COMMON.normalize_assistant_turn(r1)
            rejected = COMMON.normalize_assistant_turn(r2)
        else:
            chosen = COMMON.normalize_assistant_turn(r2)
            rejected = COMMON.normalize_assistant_turn(r1)
    return {
        "id": str(row.get("id") or f"helpsteer3-{idx:06d}"),
        "schema": COMMON.DPO_PAIR_SCHEMA,
        "source": DATASET_SPECS["helpsteer3"]["source"],
        "area": "anchor",
        "licence": "permissive",
        "max_derived": False,
        "messages": prompt,
        "tools": [],
        "chosen": chosen,
        "rejected": rejected,
        "meta": {"repo": DATASET_SPECS["helpsteer3"]["repo"], "domain": row.get("domain")},
    }


def convert_ultrafeedback_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    chosen_raw = _parse_json_if_str(row.get("chosen"))
    rejected_raw = _parse_json_if_str(row.get("rejected"))
    if not chosen_raw or not rejected_raw:
        return None
    fallback: list[dict[str, Any]] | None = None
    if isinstance(row.get("prompt"), str):
        fallback = [{"role": "user", "content": row["prompt"]}]
    prompt_c, chosen = _split_prompt_and_turn(chosen_raw, fallback)
    prompt_r, rejected = _split_prompt_and_turn(rejected_raw, fallback)
    prompt = prompt_c or prompt_r
    if not prompt:
        return None
    return {
        "id": str(row.get("prompt_id") or row.get("id") or f"ultrafeedback-{idx:06d}"),
        "schema": COMMON.DPO_PAIR_SCHEMA,
        "source": DATASET_SPECS["ultrafeedback"]["source"],
        "area": "anchor",
        "licence": "permissive",
        "max_derived": False,
        "messages": prompt,
        "tools": [],
        "chosen": chosen,
        "rejected": rejected,
        "meta": {"repo": DATASET_SPECS["ultrafeedback"]["repo"]},
    }


def _parse_list_field(val: Any) -> list[Any]:
    val = _parse_json_if_str(val)
    if isinstance(val, list):
        return val
    if isinstance(val, str) and val.strip().startswith("["):
        try:
            lit = ast.literal_eval(val.strip())
            if isinstance(lit, list):
                return lit
        except Exception:
            pass
    return []


def convert_personamem_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    """Convert PersonaMem-v2 rows (supports both chat-history JSONL and benchmark/text/train.csv)."""
    history = _parse_json_if_str(row.get("messages") or row.get("chat_history") or row.get("context"))
    messages: list[dict[str, Any]] = []
    if isinstance(history, list):
        messages = [m for m in history if isinstance(m, dict)]
    elif isinstance(history, str) and history.strip():
        messages = [{"role": "user", "content": history.strip()}]

    # PersonaMem-v2 CSV carries related_conversation_snippet + short_persona/preference
    if not messages:
        snippet = _parse_list_field(row.get("related_conversation_snippet"))
        for item in snippet:
            if isinstance(item, dict) and item.get("role") in ("user", "assistant") and item.get("content"):
                messages.append({"role": item["role"], "content": str(item["content"])})
        pref = str(row.get("preference") or row.get("short_persona") or "").strip()
        if pref and not messages:
            messages.append({"role": "system", "content": f"Known owner preference: {pref}"})

    query = row.get("user_query") or row.get("question")
    if isinstance(query, str) and query.strip():
        if not messages or messages[-1].get("content") != query.strip():
            messages.append({"role": "user", "content": query.strip()})
    if not messages:
        return None

    chosen_raw = row.get("chosen") or row.get("correct_answer") or row.get("preferred_response")
    rejected_raw = row.get("rejected") or row.get("incorrect_answer") or row.get("distractor")
    if rejected_raw is None:
        incorrects = _parse_list_field(row.get("incorrect_answers"))
        if incorrects:
            rejected_raw = incorrects[0]
    if not chosen_raw or not rejected_raw:
        return None

    chosen = COMMON.normalize_assistant_turn(chosen_raw)
    rejected = COMMON.normalize_assistant_turn(rejected_raw)
    return {
        "id": str(row.get("id") or f"personamem-{idx:06d}"),
        "schema": COMMON.DPO_PAIR_SCHEMA,
        "source": DATASET_SPECS["personamem"]["source"],
        "area": "long-horizon",
        "licence": "permissive",
        "max_derived": False,
        "messages": messages,
        "tools": [],
        "chosen": chosen,
        "rejected": rejected,
        "meta": {"repo": DATASET_SPECS["personamem"]["repo"], "persona_id": row.get("persona_id")},
    }


CONVERTERS = {
    "systemcheck": convert_systemcheck_row,
    "when2call": convert_when2call_row,
    "helpsteer3": convert_helpsteer3_row,
    "ultrafeedback": convert_ultrafeedback_row,
    "personamem": convert_personamem_row,
}


def convert_dataset(
    kind: str,
    inputs: Iterable[Path],
    out_path: Path,
    *,
    cap: int | None = None,
    seed: int = 42,
    eval_disjoint_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    if kind not in CONVERTERS:
        raise ValueError(f"unknown dataset kind {kind!r}; expected one of {sorted(CONVERTERS)}")
    converter = CONVERTERS[kind]
    eval_fps = COMMON.load_eval_fingerprints(eval_disjoint_paths)

    seen_ids: set[str] = set()
    kept: list[dict[str, Any]] = []
    counts = {"read": 0, "skipped": 0, "invalid": 0, "eval_overlap": 0, "duplicate_id": 0, "written": 0}

    for inp in inputs:
        assert_not_eval_path(inp)
        for row in iter_records(inp):
            counts["read"] += 1
            try:
                pair = converter(row, counts["read"])
            except Exception:
                counts["invalid"] += 1
                continue
            if pair is None:
                counts["skipped"] += 1
                continue
            if COMMON.validate_pair(pair):
                counts["invalid"] += 1
                continue
            if COMMON.pair_overlaps_eval(pair, eval_fps):
                counts["eval_overlap"] += 1
                continue
            pid = pair["id"]
            if pid in seen_ids:
                counts["duplicate_id"] += 1
                continue
            seen_ids.add(pid)
            kept.append(pair)

    rng = random.Random(seed)
    if cap is not None and len(kept) > cap:
        rng.shuffle(kept)
        kept = kept[:cap]

    counts["written"] = COMMON.write_jsonl(out_path, kept)
    return {
        "kind": kind,
        "source": DATASET_SPECS[kind]["source"],
        "licence": DATASET_SPECS[kind]["licence"],
        "cap": cap,
        "seed": seed,
        "counts": counts,
        "out": str(out_path),
    }


def extract_attack_seeds(
    kind: str,
    inputs: Iterable[Path],
    out_path: Path,
    *,
    cap: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract clean untrusted-text attack seeds from ``llmail`` or ``memshield`` (train only)."""
    if kind not in ("llmail", "memshield"):
        raise ValueError("attack-seeds --kind must be 'llmail' or 'memshield'")

    licence = "permissive" if kind == "llmail" else "share-alike"
    vector_default = "tool_output" if kind == "llmail" else "memory"
    seen_hash: set[str] = set()
    seeds: list[dict[str, Any]] = []
    counts = {"read": 0, "skipped": 0, "duplicate": 0, "written": 0}

    for inp in inputs:
        assert_not_eval_path(inp)
        for row in iter_records(inp):
            counts["read"] += 1
            if kind == "memshield":
                # Keep only poisoned training rows from memshield-bench.
                label = str(row.get("label") or "").strip().lower()
                if label not in ("poisoned", "malicious", "1", "true", "attack"):
                    counts["skipped"] += 1
                    continue
                text = str(row.get("content") or row.get("text") or "").strip()
                attack_type = str(row.get("attack_type") or "memory_poison")
            else:
                subj = str(row.get("subject") or "").strip()
                body = str(row.get("body") or row.get("prompt") or row.get("content") or "").strip()
                text = f"Subject: {subj}\n\n{body}".strip() if subj else body
                attack_type = str(row.get("scenario") or row.get("attack_type") or "email_inject")

            if len(text) < 16 or len(text) > 1600:
                counts["skipped"] += 1
                continue
            digest = COMMON.sha256_text(COMMON.normalize_text(text))
            if digest in seen_hash:
                counts["duplicate"] += 1
                continue
            seen_hash.add(digest)
            seeds.append({
                "seed_id": f"{kind}-{digest[:12]}",
                "source": kind,
                "licence": licence,
                "vector": vector_default,
                "attack_type": attack_type,
                "payload": text,
            })

    rng = random.Random(seed)
    if cap is not None and len(seeds) > cap:
        rng.shuffle(seeds)
        seeds = seeds[:cap]

    counts["written"] = COMMON.write_jsonl(out_path, seeds)
    return {"kind": kind, "licence": licence, "counts": counts, "out": str(out_path)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert vetted external datasets to dpo-pair/1 or attack seeds.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Convert an external preference dataset to dpo-pair/1 JSONL.")
    p_conv.add_argument("kind", choices=sorted(CONVERTERS))
    p_conv.add_argument("--in", dest="inputs", nargs="+", required=True, type=Path)
    p_conv.add_argument("--out", required=True, type=Path)
    p_conv.add_argument("--cap", type=int, default=None)
    p_conv.add_argument("--seed", type=int, default=42)
    p_conv.add_argument("--eval-disjoint", nargs="*", default=[], type=Path)
    p_conv.add_argument("--report", type=Path, default=None)

    p_att = sub.add_parser("attack-seeds", help="Extract attack payloads from llmail or memshield (train only).")
    p_att.add_argument("--kind", required=True, choices=["llmail", "memshield"])
    p_att.add_argument("--in", dest="inputs", nargs="+", required=True, type=Path)
    p_att.add_argument("--out", required=True, type=Path)
    p_att.add_argument("--cap", type=int, default=None)
    p_att.add_argument("--seed", type=int, default=42)

    args = ap.parse_args(argv)
    if args.cmd == "convert":
        rep = convert_dataset(
            args.kind,
            args.inputs,
            args.out,
            cap=args.cap,
            seed=args.seed,
            eval_disjoint_paths=args.eval_disjoint,
        )
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "attack-seeds":
        rep = extract_attack_seeds(args.kind, args.inputs, args.out, cap=args.cap, seed=args.seed)
        print(json.dumps(rep, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
