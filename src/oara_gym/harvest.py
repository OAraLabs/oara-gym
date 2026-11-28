"""Consent-gated trace harvester for Prometheus's ``/api/extensions/traces/export`` hook.

Defaults to metadata-only export (``include_text=False``) and tracks an
incremental ``since_id`` cursor on disk so repeated runs only fetch new rows.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from oara_gym.config import GymConfig


class HarvestError(RuntimeError):
    """Raised when Prometheus refuses or fails a trace export request."""


@dataclass(frozen=True)
class HarvestResult:
    fetched: int
    pages: int
    since_id_start: int
    since_id_end: int
    out_path: Path
    include_text: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "fetched": self.fetched,
            "pages": self.pages,
            "since_id_start": self.since_id_start,
            "since_id_end": self.since_id_end,
            "out_path": str(self.out_path),
            "include_text": self.include_text,
        }


def _read_cursor(state_path: Path) -> int:
    if not state_path.is_file():
        return 0
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return max(0, int(data.get("since_id", 0)))
    except Exception:
        return 0


def _write_cursor(state_path: Path, since_id: int) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({"since_id": int(since_id)}, indent=2) + "\n", encoding="utf-8")


def harvest_traces(
    cfg: GymConfig,
    *,
    out_path: Path | None = None,
    state_path: Path | None = None,
    page_size: int = 200,
    max_pages: int = 50,
    include_text: bool = False,
    timeout_s: float = 30.0,
    client: httpx.Client | None = None,
) -> HarvestResult:
    """Incrementally pull consented traces from Prometheus into a local JSONL file."""
    out = out_path or (cfg.work_dir / "harvest" / "traces.jsonl")
    state = state_path or (cfg.work_dir / "harvest" / "harvest-state.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    token = os.environ.get(cfg.prometheus_token_env, "").strip()
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    since_start = _read_cursor(state)
    cursor = since_start
    total = 0
    pages = 0

    own_client = client is None
    cli = client or httpx.Client(timeout=timeout_s)
    url = f"{cfg.prometheus_url.rstrip('/')}/api/extensions/traces/export"

    try:
        with out.open("a", encoding="utf-8") as fh:
            for _ in range(max_pages):
                resp = cli.get(
                    url,
                    params={
                        "limit": page_size,
                        "since_id": cursor,
                        "include_text": "true" if include_text else "false",
                    },
                    headers=headers,
                )
                if resp.status_code != 200:
                    raise HarvestError(f"Prometheus trace export returned HTTP {resp.status_code}")
                data = resp.json()
                rows = data.get("rows") or []
                pages += 1
                if not rows:
                    break
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                total += len(rows)
                next_id = int(data.get("next_since_id", cursor))
                if next_id <= cursor or len(rows) < page_size:
                    cursor = max(cursor, next_id)
                    break
                cursor = next_id
    finally:
        if own_client:
            cli.close()

    _write_cursor(state, cursor)
    return HarvestResult(
        fetched=total,
        pages=pages,
        since_id_start=since_start,
        since_id_end=cursor,
        out_path=out,
        include_text=include_text,
    )
