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

    p_harv = sub.add_parser("harvest", help="Pull consented local traces from Prometheus")
    p_harv.add_argument("--out", type=Path, default=None)
    p_harv.add_argument("--include-text", action="store_true")
    p_harv.add_argument("--page-size", type=int, default=200)

    p_q = sub.add_parser("quantize", help="Plan or run LoRA merge + GGUF quantization")
    p_q.add_argument("--base-model", type=Path, required=True)
    p_q.add_argument("--adapter", type=Path, default=None)
    p_q.add_argument("--out", type=Path, required=True)
    p_q.add_argument("--name", required=True)
    p_q.add_argument("--quants", default="Q4_K_M,Q5_K_M")
    p_q.add_argument("--min-free-gib", type=float, default=10.0)
    p_q.add_argument("--dry-run", action="store_true")

    p_gate = sub.add_parser("gate", help="Evaluate statistical gates on candidate JSON scores")
    p_gate.add_argument("--candidate", type=Path, required=True)
    p_gate.add_argument("--rules", type=Path, required=True)
    p_gate.add_argument("--baseline", type=Path, default=None)

    p_run = sub.add_parser("run", help="Load a YAML recipe and plan or execute pipeline stages")
    p_run.add_argument("recipe", help="Path or recipe name inside paths.recipes_dir")
    p_run.add_argument("--dry-run", action="store_true", help="Print the resolved stage plan without executing")
    p_run.add_argument(
        "--stage",
        action="append",
        default=None,
        help="Execute only the named stage(s) (repeatable)",
    )

    sub.add_parser("train-sft", help="Run the standalone LoRA/QLoRA SFT trainer")
    sub.add_parser("train-dpo", help="Run the standalone LoRA/QLoRA DPO trainer")
    sub.add_parser("build-cua-pairs", help="Build on-prem visual near-miss DPO pairs from cua-trace/1")

    args, extra = ap.parse_known_args(argv)
    if extra and args.cmd not in ("train-sft", "train-dpo", "build-cua-pairs"):
        ap.error(f"unrecognized arguments: {' '.join(extra)}")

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
        print(json.dumps(snapshot_runs(cfg.runs_dir, models_dir=cfg.models_dir), indent=2))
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

    if args.cmd == "harvest":
        from oara_gym.harvest import harvest_traces

        res = harvest_traces(
            cfg,
            out_path=args.out,
            include_text=args.include_text,
            page_size=args.page_size,
        )
        print(json.dumps(res.as_dict(), indent=2))
        return 0

    if args.cmd == "quantize":
        from oara_gym.quantize import build_quantize_plan, execute_quantize_plan

        quants = [q.strip() for q in args.quants.split(",") if q.strip()]
        plan = build_quantize_plan(
            base_model=args.base_model,
            adapter_dir=args.adapter,
            out_dir=args.out,
            name=args.name,
            quants=quants,
            min_free_gib=args.min_free_gib,
        )
        res = execute_quantize_plan(plan, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "gate":
        from oara_gym.gates import GateRule, evaluate_gates

        cand = json.loads(args.candidate.read_text(encoding="utf-8"))
        base = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
        raw_rules = json.loads(args.rules.read_text(encoding="utf-8"))
        rules = [GateRule(**r) for r in raw_rules]
        verdict = evaluate_gates(cand, rules, baseline_scores=base)
        print(json.dumps(verdict.as_dict(), indent=2))
        return 0 if verdict.passed else 1

    if args.cmd == "run":
        from oara_gym.runner import execute_recipe, load_recipe

        spec = load_recipe(args.recipe, cfg.recipes_dir)
        if args.dry_run:
            print(json.dumps(spec.plan(cfg), indent=2))
            return 0
        state = execute_recipe(spec, cfg, dry_run=False, only_stages=args.stage)
        print(json.dumps(state, indent=2))
        return 0 if state.get("status") == "done" else 1

    if args.cmd == "train-sft":
        from oara_gym.sft import main as sft_main

        rest = list(extra)
        if rest and rest[0] == "--":
            rest = rest[1:]
        return sft_main(rest)

    if args.cmd == "train-dpo":
        from oara_gym.dpo.train_dpo import main as dpo_main

        rest = list(extra)
        if rest and rest[0] == "--":
            rest = rest[1:]
        return dpo_main(rest)

    if args.cmd == "build-cua-pairs":
        from oara_gym.dpo.build_cua_pairs import main as cua_pairs_main

        rest = list(extra)
        if rest and rest[0] == "--":
            rest = rest[1:]
        return cua_pairs_main(rest)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
