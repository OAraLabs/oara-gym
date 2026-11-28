"""Generic LoRA merge + GGUF quantization planner and runner for OAra Gym.

Plans and executes:
  1. Optional LoRA adapter merge into a Hugging Face safetensors directory
  2. ``convert_hf_to_gguf.py`` conversion to F16 / BF16 GGUF
  3. ``llama-quantize`` quantization to requested levels (e.g. Q4_K_M, Q5_K_M)
  4. SHA-256 manifest written alongside outputs
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

VALID_QUANTS = frozenset({"F16", "BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S"})


class QuantizeError(RuntimeError):
    """Raised when quantization inputs or external llama.cpp tooling are missing."""


@dataclass(frozen=True)
class QuantizePlan:
    base_model: Path
    adapter_dir: Path | None
    out_dir: Path
    name: str
    quants: tuple[str, ...]
    merged_dir: Path
    f16_gguf: Path
    outputs: dict[str, Path]
    commands: list[list[str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "oara-gym-quantize-plan/1",
            "base_model": str(self.base_model),
            "adapter_dir": str(self.adapter_dir) if self.adapter_dir else None,
            "out_dir": str(self.out_dir),
            "name": self.name,
            "quants": list(self.quants),
            "merged_dir": str(self.merged_dir),
            "f16_gguf": str(self.f16_gguf),
            "outputs": {k: str(v) for k, v in self.outputs.items()},
            "commands": self.commands,
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_quantize_plan(
    *,
    base_model: Path,
    out_dir: Path,
    name: str,
    adapter_dir: Path | None = None,
    quants: Sequence[str] = ("Q4_K_M", "Q5_K_M"),
    convert_script: Path | None = None,
    quantize_bin: str = "llama-quantize",
    min_free_gib: float = 10.0,
) -> QuantizePlan:
    """Validate inputs and construct a deterministic merge + GGUF quantization plan."""
    q_list = tuple(q.upper() for q in quants)
    if not q_list:
        raise QuantizeError("at least one quant level is required")
    invalid = [q for q in q_list if q not in VALID_QUANTS]
    if invalid:
        raise QuantizeError(f"unsupported quant levels: {invalid}")

    if adapter_dir is not None and not (adapter_dir / "adapter_config.json").is_file():
        raise QuantizeError(f"adapter_config.json not found in {adapter_dir}")

    check_root = out_dir if out_dir.exists() else out_dir.parent
    if check_root.exists():
        free_gib = shutil.disk_usage(check_root).free / (1024 ** 3)
        if free_gib < min_free_gib:
            raise QuantizeError(f"insufficient disk space: {free_gib:.1f} GiB free < {min_free_gib:.1f} GiB")

    merged_dir = out_dir / "merged-hf" if adapter_dir is not None else base_model
    f16_gguf = out_dir / f"{name}.F16.gguf"
    conv = str(convert_script or "convert_hf_to_gguf.py")
    outputs: dict[str, Path] = {}
    commands: list[list[str]] = []

    commands.append(["python3", conv, str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"])
    for q in q_list:
        if q in ("F16", "BF16"):
            outputs[q] = f16_gguf
            continue
        dst = out_dir / f"{name}.{q}.gguf"
        outputs[q] = dst
        commands.append([quantize_bin, str(f16_gguf), str(dst), q])

    return QuantizePlan(
        base_model=base_model,
        adapter_dir=adapter_dir,
        out_dir=out_dir,
        name=name,
        quants=q_list,
        merged_dir=merged_dir,
        f16_gguf=f16_gguf,
        outputs=outputs,
        commands=commands,
    )


def execute_quantize_plan(plan: QuantizePlan, *, dry_run: bool = False) -> dict[str, Any]:
    """Execute *plan* (or return its plan dict without side effects when *dry_run* is True)."""
    if dry_run:
        return {"status": "dry_run", **plan.as_dict()}

    plan.out_dir.mkdir(parents=True, exist_ok=True)
    if plan.adapter_dir is not None:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(str(plan.base_model))
        model = PeftModel.from_pretrained(model, str(plan.adapter_dir))
        merged = model.merge_and_unload()
        plan.merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(plan.merged_dir))
        AutoTokenizer.from_pretrained(str(plan.base_model)).save_pretrained(str(plan.merged_dir))

    for cmd in plan.commands:
        subprocess.run(cmd, check=True)

    checksums = {
        q: _sha256_file(path) for q, path in plan.outputs.items() if path.is_file()
    }
    manifest = {
        "schema": "oara-gym-quantize-manifest/1",
        "status": "completed",
        **plan.as_dict(),
        "sha256": checksums,
    }
    (plan.out_dir / "quantize-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
