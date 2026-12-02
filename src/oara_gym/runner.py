"""Recipe loader, stage executor, and unified pipeline state writer for ``oara-gym run``."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml

from oara_gym.config import GymConfig

PIPELINE_STATE_SCHEMA = "oara-gym-pipeline-state/1"


class RecipeError(ValueError):
    """Raised when a recipe YAML is missing or malformed."""


class StageExecutionError(RuntimeError):
    """Raised when a pipeline stage fails during execution."""


StageHandler = Callable[["RecipeSpec", GymConfig, Path, bool], dict[str, Any]]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class RecipeSpec:
    name: str
    path: Path
    version: int
    publish: bool
    licence: str
    base: dict[str, Any]
    data: dict[str, Any]
    dpo: dict[str, Any] | None
    sft: dict[str, Any] | None
    gates: list[dict[str, Any]]
    quantize: dict[str, Any] | None = None

    def stages(self) -> list[str]:
        out = ["harvest", "prepare_data"]
        if self.sft:
            out.append("train_sft")
        if self.dpo:
            out.append("train_dpo")
        out.append("quantize")
        if isinstance(self.data.get("eval"), dict) or self.data.get("eval_enabled"):
            out.append("eval")
        if isinstance(self.data.get("judge"), dict) or self.data.get("judge_enabled"):
            out.append("judge")
        out.append("gate")
        if self.data.get("promote_enabled"):
            out.append("promote")
        return out

    def plan(self, cfg: GymConfig) -> dict[str, Any]:
        run_dir = cfg.runs_dir / self.name
        return {
            "schema": "oara-gym-run-plan/1",
            "recipe": self.name,
            "recipe_path": str(self.path),
            "publish": self.publish,
            "licence": self.licence,
            "base": self.base,
            "run_dir": str(run_dir),
            "models_dir": str(cfg.models_dir),
            "stages": self.stages(),
        }


def resolve_recipe_path(ref: str | Path, recipes_dir: Path) -> Path:
    """Resolve a recipe by explicit path or by stem/filename inside *recipes_dir*."""
    p = Path(str(ref)).expanduser()
    if p.is_file():
        return p.resolve()
    for cand in (recipes_dir / str(ref), recipes_dir / f"{ref}.yaml", recipes_dir / f"{ref}.yml"):
        if cand.is_file():
            return cand.resolve()
    raise RecipeError(f"recipe not found: {ref!r} (searched {recipes_dir})")


def load_recipe(ref: str | Path, recipes_dir: Path) -> RecipeSpec:
    path = resolve_recipe_path(ref, recipes_dir)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RecipeError(f"{path}: recipe must be a YAML mapping")
    name = str(raw.get("name") or "").strip()
    if not name:
        raise RecipeError(f"{path}: missing required 'name'")
    version = int(raw.get("version") or 1)
    base = raw.get("base")
    if not isinstance(base, dict) or not base.get("hf_repo"):
        raise RecipeError(f"{path}: missing required 'base.hf_repo'")
    data = raw.get("data")
    if not isinstance(data, dict):
        raise RecipeError(f"{path}: missing required 'data' mapping")
    dpo = raw.get("dpo") if isinstance(raw.get("dpo"), dict) else None
    sft = raw.get("sft") if isinstance(raw.get("sft"), dict) else None
    quantize = raw.get("quantize") if isinstance(raw.get("quantize"), dict) else None
    gates = raw.get("gates") if isinstance(raw.get("gates"), list) else []
    return RecipeSpec(
        name=name,
        path=path,
        version=version,
        publish=bool(raw.get("publish", False)),
        licence=str(raw.get("licence", "private-only")),
        base=base,
        data=data,
        dpo=dpo,
        sft=sft,
        gates=gates,
        quantize=quantize,
    )


# ---------------------------------------------------------------------------
# Default stage handlers
# ---------------------------------------------------------------------------


def _stage_harvest(spec: RecipeSpec, cfg: GymConfig, run_dir: Path, dry_run: bool) -> dict[str, Any]:
    harvest_cfg = spec.data.get("harvest")
    if not harvest_cfg:
        return {"status": "skipped", "detail": "recipe does not enable live Prometheus harvest"}
    out_path = run_dir / "data" / "harvested-traces.jsonl"
    if dry_run:
        return {"status": "done", "detail": f"dry-run: would harvest from {cfg.prometheus_url} -> {out_path}"}
    from oara_gym.harvest import harvest_traces

    include_text = bool(harvest_cfg.get("include_text", False)) if isinstance(harvest_cfg, dict) else False
    page_size = int(harvest_cfg.get("page_size", 200)) if isinstance(harvest_cfg, dict) else 200
    res = harvest_traces(cfg, out_path=out_path, include_text=include_text, page_size=page_size)
    return {"status": "done", "detail": f"harvested {res.written} records", "metrics": res.as_dict()}


def _stage_prepare_data(spec: RecipeSpec, cfg: GymConfig, run_dir: Path, dry_run: bool) -> dict[str, Any]:
    data_dir = run_dir / "data"
    sources: list[dict[str, Any]] = []
    candidate_paths: list[tuple[str, Path]] = []

    for key in ("train_path", "val_path", "sft_train_path", "sft_val_path"):
        val = spec.data.get(key)
        if val:
            candidate_paths.append((key, Path(str(val)).expanduser()))

    for idx, src in enumerate(spec.data.get("sources") or []):
        if isinstance(src, dict) and src.get("path"):
            candidate_paths.append((f"source[{idx}]", Path(str(src["path"])).expanduser()))

    missing: list[str] = []
    total_rows = 0
    for label, p in candidate_paths:
        if not p.is_file():
            missing.append(f"{label}: {p}")
            continue
        n_rows = sum(1 for ln in p.open("r", encoding="utf-8") if ln.strip())
        total_rows += n_rows
        sources.append({"label": label, "path": str(p), "rows": n_rows, "sha256": _sha256_file(p)})

    if missing and not dry_run:
        raise StageExecutionError(f"missing dataset files: {', '.join(missing)}")

    manifest = {
        "schema": "oara-gym-dataset-manifest/1",
        "recipe": spec.name,
        "generated_at": _now_iso(),
        "total_rows": total_rows,
        "sources": sources,
        "missing": missing,
    }
    if not dry_run:
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "done",
        "detail": f"verified {len(sources)} dataset file(s), {total_rows} rows",
        "metrics": {"files": len(sources), "rows": total_rows, "missing": len(missing)},
    }


def _stage_train_sft(spec: RecipeSpec, cfg: GymConfig, run_dir: Path, dry_run: bool) -> dict[str, Any]:
    sft_cfg = spec.sft or {}
    train_path = sft_cfg.get("data") or spec.data.get("sft_train_path") or spec.data.get("train_path")
    if not train_path:
        raise StageExecutionError("train_sft requires sft.data or data.sft_train_path / data.train_path")
    val_path = sft_cfg.get("val") or spec.data.get("sft_val_path") or spec.data.get("val_path")
    sft_out = run_dir / "sft" if spec.dpo else run_dir

    argv = [
        "--data", str(Path(str(train_path)).expanduser()),
        "--out", str(sft_out),
        "--base-model", str(spec.base.get("local_path") or spec.base["hf_repo"]),
        "--load", "16bit" if str(spec.base.get("quantize_on_load", "4bit")) in ("none", "16bit", "bf16") else "4bit",
        "--lr", str(sft_cfg.get("lr", 1e-4)),
        "--epochs", str(sft_cfg.get("epochs", 1)),
        "--grad-accum", str(sft_cfg.get("grad_accum", 16)),
        "--max-seq", str(sft_cfg.get("max_seq", spec.data.get("budget_tokens", 12288))),
        "--r", str(spec.base.get("lora_r", 32)),
        "--alpha", str(spec.base.get("lora_alpha", 64)),
        "--eval-every", str(sft_cfg.get("eval_every", 50)),
        "--save-every-steps", str(sft_cfg.get("save_every_steps", 50)),
    ]
    if val_path:
        argv.extend(["--val", str(Path(str(val_path)).expanduser())])
    if spec.base.get("tokenizer_dir"):
        argv.extend(["--tokenizer-dir", str(Path(str(spec.base["tokenizer_dir"])).expanduser())])
    if spec.base.get("init_adapter"):
        argv.extend(["--init-adapter", str(Path(str(spec.base["init_adapter"])).expanduser())])
    if dry_run:
        argv.append("--dry-run")

    from oara_gym.sft import main as sft_main

    rc = sft_main(argv)
    if rc != 0:
        raise StageExecutionError(f"train_sft exited with code {rc}")
    return {"status": "done", "detail": "dry-run ok" if dry_run else f"sft adapter written to {sft_out / 'adapter'}"}


def _stage_train_dpo(spec: RecipeSpec, cfg: GymConfig, run_dir: Path, dry_run: bool) -> dict[str, Any]:
    dpo_cfg = spec.dpo or {}
    train_path = dpo_cfg.get("data") or spec.data.get("train_path")
    if not train_path:
        sources = spec.data.get("sources") or []
        if sources and isinstance(sources[0], dict) and sources[0].get("path"):
            train_path = sources[0]["path"]
    if not train_path:
        raise StageExecutionError("train_dpo requires dpo.data or data.train_path")
    val_path = dpo_cfg.get("val") or spec.data.get("val_path")

    init_adapter = spec.base.get("init_adapter")
    if not init_adapter and spec.sft and (run_dir / "sft" / "adapter").is_dir():
        init_adapter = str(run_dir / "sft" / "adapter")

    argv = [
        "--data", str(Path(str(train_path)).expanduser()),
        "--out", str(run_dir),
        "--base-model", str(spec.base.get("local_path") or spec.base["hf_repo"]),
        "--loss-type", str(dpo_cfg.get("loss_type", "sigmoid")),
        "--beta", str(dpo_cfg.get("beta", 0.1)),
        "--sft-alpha", str(dpo_cfg.get("sft_alpha", 0.0)),
        "--lr", str(dpo_cfg.get("lr", 5e-6)),
        "--epochs", str(dpo_cfg.get("epochs", 1)),
        "--grad-accum", str(dpo_cfg.get("grad_accum", 32)),
        "--max-seq", str(dpo_cfg.get("max_seq", spec.data.get("budget_tokens", 12288))),
        "--r", str(spec.base.get("lora_r", 32)),
        "--alpha", str(spec.base.get("lora_alpha", 64)),
        "--eval-every", str(dpo_cfg.get("eval_every", 50)),
        "--save-every-steps", str(dpo_cfg.get("save_every_steps", 50)),
    ]
    if val_path:
        argv.extend(["--val", str(Path(str(val_path)).expanduser())])
    if spec.base.get("tokenizer_dir"):
        argv.extend(["--tokenizer-dir", str(Path(str(spec.base["tokenizer_dir"])).expanduser())])
    if init_adapter:
        argv.extend(["--init-adapter", str(Path(str(init_adapter)).expanduser())])
    if dry_run:
        argv.append("--dry-run")

    from oara_gym.dpo.train_dpo import main as dpo_main

    rc = dpo_main(argv)
    if rc != 0:
        raise StageExecutionError(f"train_dpo exited with code {rc}")
    return {"status": "done", "detail": "dry-run ok" if dry_run else f"dpo run completed in {run_dir}"}


def _stage_quantize(spec: RecipeSpec, cfg: GymConfig, run_dir: Path, dry_run: bool) -> dict[str, Any]:
    q_cfg = spec.quantize or {}
    base_local = q_cfg.get("base_model") or spec.base.get("local_path")
    if not base_local:
        return {"status": "skipped", "detail": "no base.local_path or quantize.base_model configured"}
    from oara_gym.quantize import build_quantize_plan, execute_quantize_plan

    adapter_cand = run_dir / "adapter"
    if not adapter_cand.is_dir():
        adapter_cand = run_dir / "adapter-max-derived"
    quants = q_cfg.get("quants") or ["Q4_K_M", "Q5_K_M"]
    if isinstance(quants, str):
        quants = [q.strip() for q in quants.split(",") if q.strip()]

    plan = build_quantize_plan(
        base_model=Path(str(base_local)).expanduser(),
        adapter_dir=adapter_cand if adapter_cand.is_dir() else None,
        out_dir=cfg.models_dir,
        name=spec.name,
        quants=list(quants),
        min_free_gib=float(q_cfg.get("min_free_gib", 10.0)),
    )
    res = execute_quantize_plan(plan, dry_run=dry_run)
    return {"status": "done", "detail": f"quantize {'plan' if dry_run else 'complete'} ({','.join(quants)})", "metrics": res}


def _stage_gate(spec: RecipeSpec, cfg: GymConfig, run_dir: Path, dry_run: bool) -> dict[str, Any]:
    if not spec.gates:
        return {"status": "skipped", "detail": "no gate rules configured in recipe"}
    cand_path = run_dir / "scores.json"
    if not cand_path.is_file():
        if dry_run:
            return {"status": "done", "detail": f"dry-run: would evaluate {len(spec.gates)} gate rule(s) on {cand_path}"}
        return {"status": "skipped", "detail": f"no candidate scores at {cand_path}"}
    from oara_gym.gates import GateRule, evaluate_gates

    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    base_path = run_dir / "baseline_scores.json"
    base = json.loads(base_path.read_text(encoding="utf-8")) if base_path.is_file() else None
    rules = [GateRule(**r) for r in spec.gates]
    verdict = evaluate_gates(cand, rules, baseline_scores=base)
    gate_payload = {
        "schema": "oara-gym-gate/1",
        "candidate": spec.name,
        "evaluated_at": _now_iso(),
        **verdict.as_dict(),
    }
    if not dry_run:
        cfg.models_dir.mkdir(parents=True, exist_ok=True)
        (cfg.models_dir / f"{spec.name}.gate.json").write_text(
            json.dumps(gate_payload, indent=2) + "\n", encoding="utf-8"
        )
    if not verdict.passed:
        raise StageExecutionError(f"gate failed for {spec.name}")
    return {"status": "done", "detail": f"gate passed ({len(rules)} rules)", "metrics": gate_payload}


DEFAULT_HANDLERS: dict[str, StageHandler] = {
    "harvest": _stage_harvest,
    "prepare_data": _stage_prepare_data,
    "train_sft": _stage_train_sft,
    "train_dpo": _stage_train_dpo,
    "quantize": _stage_quantize,
    "gate": _stage_gate,
}


_GPU_STAGES = frozenset({"train_sft", "train_dpo", "quantize", "eval", "judge"})


def execute_recipe(
    spec: RecipeSpec,
    cfg: GymConfig,
    *,
    dry_run: bool = False,
    only_stages: list[str] | None = None,
    handlers: dict[str, StageHandler] | None = None,
) -> dict[str, Any]:
    """Execute *spec* stages sequentially and persist unified ``pipeline_state.json``."""
    planned_stages = spec.stages()
    if only_stages:
        unknown = [s for s in only_stages if s not in planned_stages]
        if unknown:
            raise RecipeError(f"unknown stage(s) {unknown}; valid stages for {spec.name}: {planned_stages}")
        selected = set(only_stages)
    else:
        selected = set(planned_stages)

    run_dir = cfg.runs_dir / spec.name
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "pipeline_state.json"

    stage_entries: list[dict[str, Any]] = [
        {
            "name": s,
            "status": "pending" if s in selected else "skipped",
            "started_at": None,
            "finished_at": None,
            "detail": None if s in selected else "filtered out by --stage",
            "reason": None if s in selected else "filtered_by_stage",
            "done": None,
            "total": None,
            "unit": None,
            "sec_per_unit": None,
            "metric_label": None,
            "metric_value": None,
            "metrics": None,
        }
        for s in planned_stages
    ]

    state: dict[str, Any] = {
        "schema": PIPELINE_STATE_SCHEMA,
        "run_id": spec.name,
        "recipe": spec.name,
        "recipe_path": str(spec.path),
        "base": spec.base,
        "dataset_rows": None,
        "dry_run": dry_run,
        "status": "running",
        "status_reason": None,
        "active_stage": None,
        "planned_service_pause": None,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "stages": stage_entries,
    }

    def _flush() -> None:
        state["updated_at"] = _now_iso()
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        tmp.replace(state_path)

    _flush()
    merged_handlers = dict(DEFAULT_HANDLERS)
    if handlers:
        merged_handlers.update(handlers)

    for entry in stage_entries:
        sname = entry["name"]
        if sname not in selected:
            continue
        entry["status"] = "running"
        entry["started_at"] = _now_iso()
        state["active_stage"] = sname
        state["planned_service_pause"] = "business_model" if (not dry_run and sname in _GPU_STAGES) else None
        _flush()

        handler = merged_handlers.get(sname)
        if handler is None:
            entry["status"] = "failed"
            entry["finished_at"] = _now_iso()
            entry["detail"] = f"no handler registered for stage {sname!r}"
            entry["reason"] = "missing_stage_handler"
            state["status"] = "failed"
            state["status_reason"] = "missing_stage_handler"
            state["planned_service_pause"] = None
            _flush()
            return state

        try:
            res = handler(spec, cfg, run_dir, dry_run)
            entry["status"] = str(res.get("status") or "done")
            entry["detail"] = res.get("detail")
            entry["metrics"] = res.get("metrics")
            for k in ("done", "total", "unit", "sec_per_unit", "metric_label", "metric_value", "reason"):
                if k in res:
                    entry[k] = res[k]
            if sname == "prepare_data" and isinstance(res.get("metrics"), dict):
                rows_n = res["metrics"].get("rows")
                if isinstance(rows_n, int):
                    state["dataset_rows"] = rows_n
            entry["finished_at"] = _now_iso()
            _flush()
        except Exception as exc:
            entry["status"] = "failed"
            entry["detail"] = str(exc)
            entry["reason"] = f"{sname}_failed"
            entry["finished_at"] = _now_iso()
            state["status"] = "failed"
            state["status_reason"] = f"{sname}_failed"
            state["planned_service_pause"] = None
            _flush()
            return state

    state["active_stage"] = None
    state["planned_service_pause"] = None
    state["status"] = "done"
    state["status_reason"] = "completed"
    _flush()
    return state
