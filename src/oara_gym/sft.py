"""Standalone LoRA / QLoRA Supervised Fine-Tuning (SFT) trainer for OAra Gym.

Mirrors the telemetry, checkpointing, and memory-safety conventions of
``oara_gym.dpo.train_dpo``:
- Tail-only ``lm_head`` logits (``logits_to_keep``) + chunked fp32 cross-entropy
  so long-context (12k+ token) tool-calling examples fit cleanly on 24 GiB GPUs.
- Writes ``run_state.json``, ``manifest.json``, ``train-log.jsonl``, and
  ``logs/metrics.jsonl`` so Beacon / ``oara-gym serve-status`` stream SFT runs
  identically to DPO runs.
- Refuses to train without ``--tokenizer-dir`` outside ``--dry-run`` (never
  trains on placeholder token IDs).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from oara_gym.dpo import artifact_policy as POLICY
from oara_gym.dpo import dpo_common as COMMON
from oara_gym.dpo.train_dpo import _encode_segments, lr_at

IGNORE = -100


class SFTDataError(ValueError):
    """Raised on invalid or empty SFT datasets."""


@dataclass(frozen=True)
class SFTConfig:
    base_model: str = ""
    base_revision: str | None = None
    init_adapter: str | None = None
    load: str = "4bit"  # "4bit" | "16bit"
    lr: float = 1e-4
    epochs: int = 1
    grad_accum: int = 16
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_seq: int = 12288
    r: int = 32
    alpha: int = 64
    dropout: float = 0.0
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    gradient_checkpointing: str | bool = "unsloth"
    optim: str = "adamw_8bit"
    seed: int = 42
    eval_every: int = 50
    save_every_steps: int = 50
    save_every_minutes: float = 60.0
    min_free_gib: float = 6.0
    stop_at: str | None = None
    smoke: bool = False
    smoke_examples: int = 64
    smoke_steps: int = 4


@dataclass(frozen=True)
class TokenizedExample:
    example_id: str
    input_ids: list[int]
    loss_spans: list[tuple[int, int]]
    source: str = "unknown"

    @property
    def length(self) -> int:
        return len(self.input_ids)


def _extract_text_and_spans(row: dict[str, Any], idx: int) -> tuple[str, list[list[int]], int, int]:
    """Accept either rendered rows or plain ``{prompt, completion}`` rows."""
    rend = row.get("rendered")
    if isinstance(rend, dict) and isinstance(rend.get("text"), str) and rend.get("loss_spans_char"):
        text = rend["text"]
        spans = rend["loss_spans_char"]
        p_tok = int(rend.get("prompt_tokens") or max(1, spans[0][0] // 4))
        c_tok = int(rend.get("completion_tokens") or max(1, sum(b - a for a, b in spans) // 4))
        return text, spans, p_tok, c_tok

    if isinstance(row.get("prompt"), str) and isinstance(row.get("completion"), str):
        prompt = row["prompt"]
        completion = row["completion"]
        text = prompt + completion
        spans = [[len(prompt), len(text)]]
        return text, spans, max(1, len(prompt) // 4), max(1, len(completion) // 4)

    raise SFTDataError(
        f"row {idx} ({row.get('id')}): expected either rendered{{text, loss_spans_char}} or {{prompt, completion}}"
    )


def prepare_sft_examples(
    rows: list[dict[str, Any]],
    encoder: Any | None,
    *,
    max_seq: int,
) -> tuple[list[TokenizedExample], dict[str, int]]:
    """Validate and tokenize SFT rows (or estimate lengths for ``--dry-run``)."""
    out: list[TokenizedExample] = []
    counts = {"total": len(rows), "kept": 0, "over_max_seq": 0}
    for i, row in enumerate(rows):
        text, spans_char, p_est, c_est = _extract_text_and_spans(row, i)
        ex_id = str(row.get("id") or f"sft-{i:06d}")
        source = str(row.get("source") or "unknown")
        if encoder is not None:
            ids, spans_tok = _encode_segments(text, spans_char, encoder)
        else:
            ids = [1] * (p_est + c_est)
            spans_tok = [(p_est, p_est + c_est)]
        if len(ids) > max_seq:
            counts["over_max_seq"] += 1
            continue
        if not spans_tok or sum(b - a for a, b in spans_tok) <= 0:
            raise SFTDataError(f"row {i} ({ex_id}): empty completion loss span")
        out.append(TokenizedExample(example_id=ex_id, input_ids=ids, loss_spans=spans_tok, source=source))
        counts["kept"] += 1
    return out, counts


class SFTBackend(Protocol):
    def load(self, max_seq: int) -> None: ...
    def forward_backward_example(self, example: TokenizedExample, scale: float) -> dict[str, float]: ...
    def eval_example(self, example: TokenizedExample) -> dict[str, float]: ...
    def step(self, lr: float) -> float: ...
    def zero_grad(self) -> None: ...
    def save_checkpoint(self, d: Path) -> None: ...
    def restore_checkpoint(self, d: Path) -> None: ...
    def save_adapter(self, d: Path) -> None: ...
    def peak_memory_gb(self) -> float | None: ...


class UnslothSFTBackend:
    """Memory-safe LoRA/QLoRA SFT backend using tail-only logits & chunked CE."""

    def __init__(self, cfg: SFTConfig) -> None:
        self.cfg = cfg
        self.torch: Any = None
        self.model: Any = None
        self.params: list[Any] = []
        self.opt: Any = None

    def load(self, max_seq: int) -> None:
        import unsloth  # noqa: F401
        from unsloth import FastLanguageModel
        import torch

        self.torch = torch
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        model, _ = FastLanguageModel.from_pretrained(
            model_name=cfg.base_model,
            revision=cfg.base_revision,
            max_seq_length=max_seq,
            load_in_4bit=(cfg.load == "4bit"),
            load_in_16bit=(cfg.load == "16bit"),
            full_finetuning=False,
            dtype=None,
        )

        if cfg.init_adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, cfg.init_adapter, is_trainable=True)
            if cfg.gradient_checkpointing:
                model.gradient_checkpointing_enable()
        else:
            model = FastLanguageModel.get_peft_model(
                model,
                r=cfg.r,
                lora_alpha=cfg.alpha,
                lora_dropout=cfg.dropout,
                target_modules=list(cfg.target_modules),
                bias="none",
                use_gradient_checkpointing=cfg.gradient_checkpointing,
                random_state=cfg.seed,
                max_seq_length=max_seq,
            )

        model.train()
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        if cfg.optim == "adamw_8bit":
            import bitsandbytes as bnb

            self.opt = bnb.optim.AdamW8bit(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        else:
            self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _sequence_nll(self, ids: list[int], spans: list[tuple[int, int]]) -> tuple[Any, int]:
        torch = self.torch
        F = torch.nn.functional
        device = next(self.model.parameters()).device
        seq_len = len(ids)
        x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        labels = torch.full_like(x, IGNORE)
        for a, b in spans:
            labels[0, a:b] = x[0, a:b]

        first_a = min(a for a, _ in spans)
        start_pos = max(0, first_a - 1)
        tail_k = seq_len - start_pos

        logits = self.model(input_ids=x, logits_to_keep=tail_k, use_cache=False).logits
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, start_pos + 1 :]
        mask = shift_labels != IGNORE
        active_logits = shift_logits[mask]
        active_labels = shift_labels[mask]
        n_tok = int(active_labels.numel())
        if n_tok == 0:
            return active_logits.float().sum() * 0.0, 1

        chunk_sz = 256
        total_nll = None
        for i in range(0, n_tok, chunk_sz):
            ce = F.cross_entropy(
                active_logits[i : i + chunk_sz].float(),
                active_labels[i : i + chunk_sz],
                reduction="sum",
            )
            total_nll = ce if total_nll is None else (total_nll + ce)
        return total_nll / n_tok, n_tok

    def forward_backward_example(self, example: TokenizedExample, scale: float) -> dict[str, float]:
        torch = self.torch
        try:
            loss, n_tok = self._sequence_nll(example.input_ids, example.loss_spans)
            (loss * scale).backward()
            val = float(loss.detach().item())
            del loss
            return {"loss": val, "n_tokens": float(n_tok)}
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                return {"loss": 0.0, "n_tokens": 0.0, "oom_skipped": 1.0}
            raise

    def eval_example(self, example: TokenizedExample) -> dict[str, float]:
        self.model.eval()
        try:
            with self.torch.no_grad():
                loss, n_tok = self._sequence_nll(example.input_ids, example.loss_spans)
                return {"loss": float(loss.item()), "n_tokens": float(n_tok)}
        finally:
            self.model.train()

    def step(self, lr: float) -> float:
        for g in self.opt.param_groups:
            g["lr"] = lr
        norm = float(self.torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm or float("inf")))
        if math.isfinite(norm):
            self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return norm

    def zero_grad(self) -> None:
        self.opt.zero_grad(set_to_none=True)

    def save_adapter(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(d))

    def save_checkpoint(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.save_adapter(d / "adapter")
        self.torch.save(self.opt.state_dict(), d / "optimizer.pt")

    def restore_checkpoint(self, d: Path) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        weights = load_file(str(d / "adapter" / "adapter_model.safetensors"))
        set_peft_model_state_dict(self.model, weights)
        self.opt.load_state_dict(self.torch.load(d / "optimizer.pt", map_location="cpu", weights_only=False))

    def peak_memory_gb(self) -> float | None:
        if self.torch and self.torch.cuda.is_available():
            return round(self.torch.cuda.max_memory_allocated() / 2**30, 2)
        return None


def _check_disk_floor(out_dir: Path, min_free_gib: float) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(out_dir).free / (2**30)
    if free_gib < min_free_gib:
        raise RuntimeError(f"disk free {free_gib:.2f} GiB < required floor {min_free_gib:.2f} GiB")
    return round(free_gib, 2)


def run_sft_training(
    cfg: SFTConfig,
    train_examples: list[TokenizedExample],
    val_examples: list[TokenizedExample],
    backend: SFTBackend,
    out_dir: Path,
    *,
    data_path: Path,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute the SFT training loop with logging, evals, checkpoints, and Beacon state."""
    if not train_examples:
        raise SFTDataError("no training examples survived max_seq filter")

    rng = random.Random(cfg.seed)
    examples = list(train_examples)
    if cfg.smoke:
        rng.shuffle(examples)
        examples = examples[: min(len(examples), cfg.smoke_examples)]

    order: list[int] = []
    for _ in range(cfg.epochs):
        idxs = list(range(len(examples)))
        rng.shuffle(idxs)
        order.extend(idxs)

    total_steps = max(1, len(order) // max(1, cfg.grad_accum))
    if cfg.smoke:
        total_steps = min(total_steps, cfg.smoke_steps)
    warmup_steps = int(round(total_steps * cfg.warmup_ratio))

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train-log.jsonl"
    metrics_dir = out_dir / "logs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "metrics.jsonl"
    state_path = out_dir / "state.json"
    run_state_path = out_dir / "run_state.json"
    ckpt_dir = out_dir / "checkpoints" / "latest"

    backend.load(cfg.max_seq)
    start_step = 0
    created_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    val_history: list[dict[str, Any]] = []
    if resume and state_path.is_file() and ckpt_dir.is_dir():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        start_step = int(st.get("step", 0))
        backend.restore_checkpoint(ckpt_dir)
        if run_state_path.is_file():
            prev_rs = json.loads(run_state_path.read_text(encoding="utf-8"))
            if prev_rs.get("created_at"):
                created_iso = str(prev_rs["created_at"])
            val_history = [v for v in (prev_rs.get("val_history") or []) if int(v.get("step", 0)) <= start_step]

    run_start_mono = time.monotonic()
    stop_ts = datetime.fromisoformat(cfg.stop_at).timestamp() if cfg.stop_at else None
    last_save_ts = time.monotonic()
    stopped_early = False
    step_metrics: list[dict[str, float]] = []

    def _write_state(step_num: int, status: str) -> None:
        now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        elapsed = max(1e-6, time.monotonic() - run_start_mono)
        done_now = max(0, step_num - start_step)
        eta_iso = None
        if done_now > 0 and step_num < total_steps:
            rem_sec = (total_steps - step_num) * (elapsed / done_now)
            eta_iso = datetime.fromtimestamp(time.time() + rem_sec).astimezone().isoformat(timespec="seconds")
        run_state = {
            "created_at": created_iso,
            "updated_at": now_iso,
            "schedule": {"total_steps": total_steps},
            "progress": {
                "step": step_num,
                "total_steps": total_steps,
                "epoch": round(step_num / max(1, total_steps) * cfg.epochs, 3),
                "epochs": cfg.epochs,
                "eta_at": eta_iso,
                "updated_at": now_iso,
            },
            "val_history": val_history,
        }
        run_state_path.write_text(json.dumps(run_state, indent=2) + "\n", encoding="utf-8")
        live_manifest = {
            "schema": POLICY.TRAIN_MANIFEST_SCHEMA,
            "trainer": "train_sft.py",
            "status": status,
            "epochs_done": list(range(1, cfg.epochs + 1)) if status == "done" else [],
        }
        (out_dir / "manifest.json").write_text(json.dumps(live_manifest, indent=2) + "\n", encoding="utf-8")

    _write_state(start_step, "running")

    def _run_val(step_num: int) -> dict[str, Any] | None:
        if not val_examples:
            return None
        total_loss = 0.0
        for ve in val_examples:
            total_loss += backend.eval_example(ve)["loss"]
        n = len(val_examples)
        mean_loss = total_loss / n
        rec = {
            "step": step_num,
            "val_loss": round(mean_loss, 5),
            "val_ppl": round(math.exp(min(20.0, mean_loss)), 4),
            "n_val": n,
        }
        val_history.append(rec)
        return rec

    for step_idx in range(start_step, total_steps):
        if stop_ts is not None and time.time() >= stop_ts:
            stopped_early = True
            break
        _check_disk_floor(out_dir, cfg.min_free_gib)

        batch_start = step_idx * cfg.grad_accum
        batch_idxs = order[batch_start : batch_start + cfg.grad_accum]
        if not batch_idxs:
            break

        backend.zero_grad()
        scale = 1.0 / len(batch_idxs)
        agg_loss = 0.0
        agg_tokens = 0.0
        for idx in batch_idxs:
            m = backend.forward_backward_example(examples[idx], scale)
            agg_loss += m["loss"] * scale
            agg_tokens += m.get("n_tokens", 0.0)

        lr = lr_at(step_idx, total_steps, warmup_steps, cfg.lr)
        grad_norm = backend.step(lr)

        row_log: dict[str, Any] = {
            "step": step_idx + 1,
            "lr": lr,
            "grad_norm": round(grad_norm, 5),
            "loss": round(agg_loss, 5),
            "ppl": round(math.exp(min(20.0, agg_loss)), 4),
            "tokens": int(agg_tokens),
            "peak_mem_gb": backend.peak_memory_gb(),
        }
        step_metrics.append({"loss": agg_loss})

        if cfg.eval_every > 0 and ((step_idx + 1) % cfg.eval_every == 0 or step_idx + 1 == total_steps):
            val_rec = _run_val(step_idx + 1)
            if val_rec:
                row_log.update(val_rec)

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(row_log) + "\n")
        now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps({"step": step_idx + 1, "loss": round(agg_loss, 5), "at": now_iso}) + "\n")
        _write_state(step_idx + 1, "running")

        now_mono = time.monotonic()
        need_save = (
            (cfg.save_every_steps > 0 and (step_idx + 1) % cfg.save_every_steps == 0)
            or (cfg.save_every_minutes > 0 and (now_mono - last_save_ts) >= cfg.save_every_minutes * 60.0)
        )
        if need_save:
            backend.save_checkpoint(ckpt_dir)
            backend.save_adapter(out_dir / f"checkpoint-{step_idx + 1}")
            state_path.write_text(
                json.dumps({"step": step_idx + 1, "total_steps": total_steps}, indent=2) + "\n",
                encoding="utf-8",
            )
            last_save_ts = now_mono

    final_adapter = out_dir / "adapter"
    backend.save_adapter(final_adapter)
    final_status = "stopped" if stopped_early else "done"
    completed = start_step + len(step_metrics)
    _write_state(completed, final_status)

    manifest: dict[str, Any] = {
        "schema": POLICY.TRAIN_MANIFEST_SCHEMA,
        "trainer": "train_sft.py",
        "status": final_status,
        "epochs_done": [] if stopped_early else list(range(1, cfg.epochs + 1)),
        "base_model": cfg.base_model,
        "base_revision": cfg.base_revision,
        "init_adapter": cfg.init_adapter,
        "data": {
            "path": str(data_path),
            "n_train": len(examples),
            "n_val": len(val_examples),
        },
        "adapter_dir": str(final_adapter),
        "config": asdict(cfg),
        "steps_completed": completed,
        "total_steps": total_steps,
        "stopped_early": stopped_early,
        "final_metrics": step_metrics[-1] if step_metrics else {},
        "val_history": val_history,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="train_sft.py", description="LoRA / QLoRA SFT trainer for OAra Gym")
    ap.add_argument("--data", type=Path, required=True, help="JSONL SFT training file")
    ap.add_argument("--val", type=Path, default=None, help="Optional JSONL validation file")
    ap.add_argument("--tokenizer-dir", type=Path, default=None, help="Directory containing tokenizer.json")
    ap.add_argument("--base-model", default="", help="HF repo ID or local path to base model")
    ap.add_argument("--base-revision", default=None)
    ap.add_argument("--init-adapter", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--load", choices=["4bit", "16bit"], default="4bit")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-seq", type=int, default=12288)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--optim", choices=["adamw_8bit", "adamw"], default="adamw_8bit")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every-steps", type=int, default=50)
    ap.add_argument("--save-every-minutes", type=float, default=60.0)
    ap.add_argument("--min-free-gib", type=float, default=6.0)
    ap.add_argument("--stop-at", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = COMMON.read_jsonl(args.data)
    val_rows = COMMON.read_jsonl(args.val) if args.val else []

    encoder = None
    if args.tokenizer_dir is not None:
        rnd = COMMON.load_render()
        encoder = rnd.HFTokenizer(args.tokenizer_dir / "tokenizer.json")

    train_examples, train_counts = prepare_sft_examples(rows, encoder, max_seq=args.max_seq)
    val_examples, val_counts = (
        prepare_sft_examples(val_rows, encoder, max_seq=args.max_seq)
        if val_rows
        else ([], {"total": 0, "kept": 0})
    )

    cfg = SFTConfig(
        base_model=args.base_model,
        base_revision=args.base_revision,
        init_adapter=str(args.init_adapter) if args.init_adapter else None,
        load=args.load,
        lr=args.lr,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        max_seq=args.max_seq,
        r=args.r,
        alpha=args.alpha,
        dropout=args.dropout,
        optim=args.optim,
        seed=args.seed,
        eval_every=args.eval_every,
        save_every_steps=args.save_every_steps,
        save_every_minutes=args.save_every_minutes,
        min_free_gib=args.min_free_gib,
        stop_at=args.stop_at,
        smoke=args.smoke,
    )

    if args.dry_run:
        lengths = [e.length for e in train_examples]
        summary = {
            "mode": "dry-run",
            "trainer": "train_sft.py",
            "data": str(args.data),
            "adapter_dir": str(args.out / "adapter"),
            "train_counts": train_counts,
            "val_counts": val_counts,
            "token_stats": {
                "min": min(lengths) if lengths else 0,
                "median": sorted(lengths)[len(lengths) // 2] if lengths else 0,
                "max": max(lengths) if lengths else 0,
            },
            "estimated_steps": max(1, (len(train_examples) * cfg.epochs) // max(1, cfg.grad_accum)),
            "lr": cfg.lr,
            "load": cfg.load,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if not cfg.base_model:
        print("[train_sft] ERROR: --base-model is required outside --dry-run", file=sys.stderr)
        return 2
    if encoder is None:
        print(
            "[train_sft] ERROR: --tokenizer-dir is required outside --dry-run (never train on placeholder token IDs)",
            file=sys.stderr,
        )
        return 2

    backend = UnslothSFTBackend(cfg)
    manifest = run_sft_training(
        cfg,
        train_examples,
        val_examples,
        backend,
        args.out,
        data_path=args.data,
        resume=args.resume,
    )
    print(
        json.dumps(
            {"status": "ok", "steps": manifest["steps_completed"], "adapter_dir": manifest["adapter_dir"]},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
