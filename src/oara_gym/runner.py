"""Recipe loader and pipeline stage planner for ``oara-gym run <recipe>``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from oara_gym.config import GymConfig


class RecipeError(ValueError):
    """Raised when a recipe YAML is missing or malformed."""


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

    def stages(self) -> list[str]:
        out = ["harvest", "prepare_data"]
        if self.sft:
            out.append("train_sft")
        if self.dpo:
            out.append("train_dpo")
        out.extend(["quantize", "gate"])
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
    )
