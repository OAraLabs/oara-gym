"""CLI entry point for ``oara-gym``."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from oara_gym.config import DEFAULT_CONFIG_PATH, load_config
from oara_gym.server import snapshot_runs


_DEFAULT_YAML = """# OAra Gym configuration (single-machine default).
prometheus:
  url: http://127.0.0.1:8005
  token_env: PROMETHEUS_API_TOKEN

paths:
  work_dir: ~/.local/share/oara-gym
  recipes_dir: ~/.config/oara-gym/recipes

status_service:
  host: 127.0.0.1
  port: 18097
  token_env: OARA_GYM_READ_TOKEN

control_service:
  enabled: false
  host: 127.0.0.1
  port: 18098
  token_env: OARA_GYM_CONTROL_TOKEN
  intent_ttl_s: 120
  min_interval_s: 600
  max_per_day: 6
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="oara-gym", description="OAra Gym Extension CLI")
    ap.add_argument("--config", type=Path, default=None, help="Path to gym.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Write a starter gym.yaml config")
    p_init.add_argument("--force", action="store_true")

    sub.add_parser("status", help="Print counts-only JSON status of local runs")
    sub.add_parser("serve-status", help="Run read-only status + /integration/manifest HTTP service")
    sub.add_parser("serve-control", help="Run separate two-step control HTTP service")

    args = ap.parse_args(argv)

    if args.cmd == "init":
        target = (args.config or DEFAULT_CONFIG_PATH).expanduser()
        if target.exists() and not args.force:
            print(f"Config already exists: {target} (pass --force to overwrite)")
            return 1
        example = Path(__file__).resolve().parents[2] / "gym.example.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        if example.is_file():
            shutil.copy2(example, target)
        else:
            target.write_text(_DEFAULT_YAML, encoding="utf-8")
        print(f"Wrote {target}")
        return 0

    cfg = load_config(args.config)

    if args.cmd == "status":
        print(json.dumps(snapshot_runs(cfg.runs_dir), indent=2))
        return 0

    if args.cmd == "serve-status":
        import uvicorn
        from oara_gym.server import create_status_app

        uvicorn.run(create_status_app(cfg), host=cfg.status_service.host, port=cfg.status_service.port)
        return 0

    if args.cmd == "serve-control":
        import uvicorn
        from oara_gym.control import create_control_app

        uvicorn.run(create_control_app(cfg), host=cfg.control_service.host, port=cfg.control_service.port)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
