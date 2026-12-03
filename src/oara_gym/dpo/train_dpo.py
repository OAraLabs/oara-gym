#!/usr/bin/env python3
"""Phase 5b: Unsloth LoRA DPO (or SimPO) on top of an SFT adapter or Instruct base.

Designed as a drop-in companion to ``train_qlora.py`` for single-24-GiB GPU runs
(RTX 4090) and multi-GPU / DGX Spark runs:

* **Dual-adapter zero-extra-VRAM reference model:** when ``--init-adapter`` is
  given (e.g. a round-5 SFT adapter), the 4-bit base model is loaded ONCE, with
  two PEFT adapters attached:
    - ``"policy"`` (trainable, initialized from ``--init-adapter``)
    - ``"ref"``    (frozen copy of ``--init-adapter``, ~80 MB VRAM)
  Reference log-probs run under ``model.set_adapter("ref")`` with ``no_grad()``,
  keeping KL anchored to the SFT checkpoint rather than drifting back to the raw
  base. Without ``--init-adapter``, ``model.disable_adapter()`` provides the
  Instruct base reference.
* **Drop-in PEFT adapter output:** saves ONLY the ``"policy"`` adapter directly
  into ``<out>/adapter`` (or ``<out>/adapter-max-derived``), matching the exact
  layout ``quantize.py`` and ``post_train.py`` expect.
* **Exact segment tokenization & loss masking:** prompt tokens are masked with
  ``-100``; sequence log-probs sum strictly over completion tokens.
* **Safety nets:** ``--dry-run`` (no torch/GPU), ``--smoke``, ``--stop-at``
  overnight Gym window stop, ``--min-free-gib`` disk floor, ``--resume``,
  and ``artifact_policy.py`` dual-approval Max-derived guards.

Usage:
    # 1. Dry run (no GPU / torch needed): inspect tokenization, spans, and guards
    python3 scripts/distill/train_dpo.py \\
        --data data/distill/dpo-r6/dpo-train.jsonl \\
        --val  data/distill/dpo-r6/dpo-val.jsonl \\
        --out  data/distill/runs/9b-r6-dpo-max-derived \\
        --dry-run

    # 2. Full 1-epoch LoRA DPO on top of r5 SFT adapter (RTX 4090)
    HF_HUB_OFFLINE=1 python3 scripts/distill/train_dpo.py \\
        --data ~/distill/dpo-r6/dpo-train.jsonl \\
        --val  ~/distill/dpo-r6/dpo-val.jsonl \\
        --base-model ~/distill/models/qwen3.5-9b-base \\
        --base-revision <pinned-sha> \\
        --init-adapter ~/distill/runs/r5/adapter-max-derived \\
        --out ~/distill/runs/9b-r6-dpo-max-derived \\
        --beta 0.1 --lr 5e-6 --epochs 1 --grad-accum 32 \\
        --i-have-operator-approval-for-max-derived-data
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Protocol

HERE = Path(__file__).resolve().parent
IGNORE = -100
SEQ_LADDER = (16384, 12288, 8192, 6144, 4096)


def _load_sibling(name: str) -> Any:
    mod_name = f"_distill_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = HERE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


COMMON = _load_sibling("dpo_common")
POLICY = _load_sibling("artifact_policy")


class DataError(ValueError):
    """Malformed or unrendered DPO pair."""


class UsageError(ValueError):
    """Invalid CLI flags or policy refusal."""


@dataclass
class DPOConfig:
    base_model: str = ""
    base_revision: str | None = None
    init_adapter: str | None = None
    load: str = "4bit"
    loss_type: str = "sigmoid"       # "sigmoid" (standard DPO) | "simpo"
    beta: float = 0.1                # 0.1 for DPO; ~2.5 for SimPO
    simpo_gamma: float = 0.5         # target margin for SimPO
    sft_alpha: float = 0.0           # optional small NLL anchor on chosen tokens (e.g. 0.05)
    lr: float = 5e-6                 # NEVER SFT-scale LR (5e-6 for 9B, 2e-6 for 27B)
    epochs: int = 1                  # STOP at 1 epoch to avoid surface overfitting
    grad_accum: int = 32
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_seq: int = 8192
    r: int = 32
    alpha: int = 64
    dropout: float = 0.0
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    )
    gradient_checkpointing: str = "unsloth"
    optim: str = "adamw_8bit"
    seed: int = 42
    eval_every: int = 50
    save_every_steps: int = 100
    save_every_minutes: float = 60.0
    min_free_gib: float = 6.0
    stop_at: str | None = None
    smoke: bool = False
    smoke_examples: int = 200
    smoke_steps: int = 50
    vision: bool = False
    freeze_vision_tower: bool = True
    image_root: str | None = None


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    """Linear warmup followed by cosine decay to 0.1 * peak."""
    if total <= 0:
        return peak
    if warmup > 0 and step < warmup:
        return peak * float(step + 1) / float(warmup)
    progress = min(1.0, max(0.0, float(step - warmup) / max(1, total - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (0.1 + 0.9 * cosine)


def compute_dpo_metrics(
    policy_chosen_logp: float,
    policy_rejected_logp: float,
    ref_chosen_logp: float,
    ref_rejected_logp: float,
    *,
    beta: float = 0.1,
    loss_type: str = "sigmoid",
    simpo_gamma: float = 0.5,
    chosen_len: int = 1,
    rejected_len: int = 1,
    sft_alpha: float = 0.0,
) -> dict[str, float]:
    """Pure-Python scalar DPO / SimPO loss and diagnostics (exact reference for tests)."""
    if loss_type == "simpo":
        rc = beta * (policy_chosen_logp / max(1, chosen_len))
        rr = beta * (policy_rejected_logp / max(1, rejected_len))
        logits = rc - rr - beta * simpo_gamma
    else:
        rc = beta * (policy_chosen_logp - ref_chosen_logp)
        rr = beta * (policy_rejected_logp - ref_rejected_logp)
        logits = rc - rr

    # Numerically stable -log(sigmoid(logits)) = log(1 + exp(-logits))
    if logits >= 0:
        dpo_loss = math.log1p(math.exp(-logits))
    else:
        dpo_loss = -logits + math.log1p(math.exp(logits))

    nll = -(policy_chosen_logp / max(1, chosen_len))
    total_loss = dpo_loss + sft_alpha * nll
    return {
        "loss": total_loss,
        "dpo_loss": dpo_loss,
        "nll": nll,
        "reward_chosen": rc,
        "reward_rejected": rr,
        "margin": rc - rr,
        "acc": 1.0 if rc > rr else 0.0,
    }


def _dataset_report_beside(data_path: Path) -> dict[str, Any] | None:
    cand = data_path.parent / "dpo-report.json"
    if cand.is_file():
        return json.loads(cand.read_text(encoding="utf-8"))
    return None


def check_max_derived_guard(
    rows: list[dict[str, Any]],
    data_path: Path,
    out_dir: Path,
    *,
    operator_approved: bool,
    dry_run: bool,
    init_adapter: Path | None = None,
) -> tuple[bool, list[str]]:
    """Enforce ``artifact_policy.py`` dual-approval guard for Max-derived DPO runs."""
    report = _dataset_report_beside(data_path)
    data_max = any(bool(r.get("max_derived", True)) for r in rows)
    if report and report.get("data_policy", {}).get("max_derived"):
        data_max = True
    if init_adapter is not None and POLICY.TAG in str(init_adapter):
        data_max = True

    approvals: list[str] = []
    if report:
        allow = report.get("data_policy", {}).get("max_derived_allow")
        if isinstance(allow, dict) and allow.get("allowed"):
            ref = allow.get("approval") or allow.get("ref")
            if ref:
                approvals.append(str(ref))
        elif isinstance(allow, str) and allow.strip():
            approvals.append(allow.strip())

    if not data_max or dry_run:
        return data_max, approvals

    if not operator_approved:
        raise UsageError(
            "Refused: dataset or init-adapter is max-derived; pass "
            "--i-have-operator-approval-for-max-derived-data to run locally."
        )
    if not approvals and any(bool(r.get("max_derived")) for r in rows):
        raise UsageError(
            "Refused: max-derived dataset has no recorded approval in dpo-report.json "
            "(build with build_dpo_pairs.py mix --allow-max-derived --max-derived-approval <ref>)."
        )
    if POLICY.TAG not in out_dir.name:
        raise UsageError(
            f"Refused: max-derived run --out directory name ({out_dir.name!r}) must include {POLICY.TAG!r}."
        )
    approvals.append("--i-have-operator-approval-for-max-derived-data")
    return True, approvals


def adapter_dir(out_dir: Path, is_max_derived: bool) -> Path:
    return out_dir / (f"adapter-{POLICY.TAG}" if is_max_derived else "adapter")


def _encode_segments(text: str, char_spans: list[list[int]], encoder: Any) -> tuple[list[int], list[tuple[int, int]]]:
    """Segment-exact tokenization matching ``render.py`` and ``train_qlora.py``."""
    ids: list[int] = []
    tok_spans: list[tuple[int, int]] = []
    cursor = 0
    for a, b in char_spans:
        if a > cursor:
            ids.extend(encoder.encode_ids(text[cursor:a]))
        start_tok = len(ids)
        ids.extend(encoder.encode_ids(text[a:b]))
        end_tok = len(ids)
        tok_spans.append((start_tok, end_tok))
        cursor = b
    if cursor < len(text):
        ids.extend(encoder.encode_ids(text[cursor:]))
    return ids, tok_spans


@dataclass
class TokenizedPair:
    pair_id: str
    chosen_ids: list[int]
    chosen_spans: list[tuple[int, int]]
    rejected_ids: list[int]
    rejected_spans: list[tuple[int, int]]
    source: str
    area: str
    image_paths: list[str] = field(default_factory=list)
    on_prem_only: bool = False

    @property
    def max_len(self) -> int:
        return max(len(self.chosen_ids), len(self.rejected_ids))

    @property
    def is_vision(self) -> bool:
        return bool(self.image_paths)


_VISION_TOWER_SEGMENTS = (
    "visual.",
    "vision_tower.",
    "vision_model.",
)
_PROJECTOR_SEGMENTS = (
    "merger.",
    "mm_projector.",
    "multi_modal_projector.",
    "visual.merger.",
)


def freeze_vision_parameters(model: Any) -> tuple[int, int]:
    """Freeze vision encoder weights (`visual.*`) while keeping projector + LLM LoRA trainable.

    Returns ``(frozen_count, trainable_count)``.
    """
    frozen = 0
    trainable = 0
    for name, param in model.named_parameters():
        lname = str(name).lower()
        is_projector = any(seg in lname for seg in _PROJECTOR_SEGMENTS)
        is_vision_tower = any(seg in lname for seg in _VISION_TOWER_SEGMENTS)
        if is_vision_tower and not is_projector:
            param.requires_grad = False
            frozen += 1
        elif getattr(param, "requires_grad", False):
            trainable += 1
    return frozen, trainable


def _resolve_pair_images(row: dict[str, Any], image_root: Path | None) -> list[str]:
    imgs = row.get("images")
    if not isinstance(imgs, list):
        return []
    out: list[str] = []
    for item in imgs:
        if not isinstance(item, dict):
            continue
        raw_p = item.get("path")
        if not isinstance(raw_p, str) or not raw_p.strip():
            continue
        p = Path(raw_p)
        if not p.is_absolute() and image_root is not None:
            p = image_root / p
        out.append(str(p))
    return out


def prepare_pairs(
    rows: list[dict[str, Any]],
    encoder: Any | None,
    *,
    max_seq: int,
    image_root: Path | None = None,
) -> tuple[list[TokenizedPair], dict[str, int]]:
    """Validate and tokenize rendered DPO pairs (text `dpo-pair/1` + vision `dpo-pair-vision/1`)."""
    out: list[TokenizedPair] = []
    counts = {
        "total": len(rows),
        "kept": 0,
        "over_max_seq": 0,
        "unrendered": 0,
        "text_pairs": 0,
        "vision_pairs": 0,
    }
    for i, row in enumerate(rows):
        errs = COMMON.validate_pair(row)
        if errs:
            raise DataError(f"row {i} ({row.get('id')}): {'; '.join(errs)}")
        img_paths = _resolve_pair_images(row, image_root)
        is_vision = row.get("schema") == getattr(COMMON, "DPO_VISION_PAIR_SCHEMA", "dpo-pair-vision/1") or bool(img_paths)
        on_prem_only = bool(row.get("on_prem_only")) or is_vision
        rend = row.get("rendered")
        if not isinstance(rend, dict):
            counts["unrendered"] += 1
            if encoder is None:
                # Dry-run on unrendered pairs: estimate token length from char count (~4 chars/tok)
                p_est = max(1, len(json.dumps(row["messages"], ensure_ascii=False)) // 4)
                c_est = max(1, len(json.dumps(row["chosen"], ensure_ascii=False)) // 4)
                r_est = max(1, len(json.dumps(row["rejected"], ensure_ascii=False)) // 4)
                if max(p_est + c_est, p_est + r_est) > max_seq:
                    counts["over_max_seq"] += 1
                    continue
                out.append(TokenizedPair(
                    pair_id=row["id"],
                    chosen_ids=[1] * (p_est + c_est),
                    chosen_spans=[(p_est, p_est + c_est)],
                    rejected_ids=[1] * (p_est + r_est),
                    rejected_spans=[(p_est, p_est + r_est)],
                    source=row["source"],
                    area=row["area"],
                    image_paths=img_paths,
                    on_prem_only=on_prem_only,
                ))
                counts["kept"] += 1
                counts["vision_pairs" if is_vision else "text_pairs"] += 1
                continue
            raise DataError(f"row {i} ({row.get('id')}): missing 'rendered' block; run build_dpo_pairs.py mix --tokenizer-dir")

        if encoder is not None:
            c_ids, c_spans = _encode_segments(rend["chosen_text"], rend["chosen_loss_spans_char"], encoder)
            r_ids, r_spans = _encode_segments(rend["rejected_text"], rend["rejected_loss_spans_char"], encoder)
            if rend.get("chosen_loss_spans_tok") and [list(s) for s in c_spans] != rend["chosen_loss_spans_tok"]:
                raise DataError(f"row {row['id']}: chosen_loss_spans_tok mismatch against tokenizer")
            if rend.get("rejected_loss_spans_tok") and [list(s) for s in r_spans] != rend["rejected_loss_spans_tok"]:
                raise DataError(f"row {row['id']}: rejected_loss_spans_tok mismatch against tokenizer")
        else:
            p_len = int(rend["prompt_tokens"])
            c_len = int(rend["chosen_tokens"])
            r_len = int(rend["rejected_tokens"])
            c_ids = [1] * (p_len + c_len)
            c_spans = [(p_len, p_len + c_len)]
            r_ids = [1] * (p_len + r_len)
            r_spans = [(p_len, p_len + r_len)]

        if max(len(c_ids), len(r_ids)) > max_seq:
            counts["over_max_seq"] += 1
            continue
        out.append(TokenizedPair(
            pair_id=row["id"],
            chosen_ids=c_ids,
            chosen_spans=c_spans,
            rejected_ids=r_ids,
            rejected_spans=r_spans,
            source=row["source"],
            area=row["area"],
            image_paths=img_paths,
            on_prem_only=on_prem_only,
        ))
        counts["kept"] += 1
        counts["vision_pairs" if is_vision else "text_pairs"] += 1
    return out, counts


class DPOBackend(Protocol):
    def load(self, max_seq: int) -> None: ...
    def forward_backward_pair(self, pair: TokenizedPair, scale: float) -> dict[str, float]: ...
    def eval_pair(self, pair: TokenizedPair) -> dict[str, float]: ...
    def step(self, lr: float) -> float: ...
    def zero_grad(self) -> None: ...
    def save_checkpoint(self, d: Path) -> None: ...
    def restore_checkpoint(self, d: Path) -> None: ...
    def save_adapter(self, d: Path) -> None: ...
    def peak_memory_gb(self) -> float | None: ...


class UnslothDPOBackend:
    """Single-base 4-bit Unsloth + PEFT dual-adapter DPO backend."""

    def __init__(self, cfg: DPOConfig) -> None:
        self.cfg = cfg
        self.model: Any = None
        self.opt: Any = None
        self.params: list[Any] = []
        self.torch: Any = None
        self.has_ref_adapter: bool = False

    def load(self, max_seq: int) -> None:
        import unsloth  # noqa: F401
        import torch
        from unsloth import FastLanguageModel

        self.torch = torch
        cfg = self.cfg
        model, _tok = FastLanguageModel.from_pretrained(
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

            # Attach trainable "policy" and frozen "ref" adapters onto the SAME 4-bit base (~80 MB extra VRAM).
            model = PeftModel.from_pretrained(model, cfg.init_adapter, adapter_name="policy", is_trainable=True)
            if cfg.loss_type != "simpo":
                model.load_adapter(cfg.init_adapter, adapter_name="ref", is_trainable=False)
                self.has_ref_adapter = True
            model.set_adapter("policy")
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
            self.has_ref_adapter = False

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

    def _sequence_logp(
        self,
        ids: list[int],
        spans: list[tuple[int, int]],
        *,
        vision_kwargs: dict[str, Any] | None = None,
    ) -> tuple[Any, int]:
        torch = self.torch
        F = torch.nn.functional
        device = next(self.model.parameters()).device
        seq_len = len(ids)
        x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        labels = torch.full_like(x, IGNORE)
        for a, b in spans:
            labels[0, a:b] = x[0, a:b]

        # Only materialize lm_head logits for the tail starting at the earliest completion token.
        # On Qwen3.5 (vocab ~248k), this cuts logit memory on 12k-token prompts from ~17 GiB to <200 MiB.
        first_a = min(a for a, _ in spans)
        start_pos = max(0, first_a - 1)
        tail_k = seq_len - start_pos

        fwd_kwargs: dict[str, Any] = {"input_ids": x, "logits_to_keep": tail_k, "use_cache": False}
        if vision_kwargs:
            fwd_kwargs.update(vision_kwargs)
        logits = self.model(**fwd_kwargs).logits
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, start_pos + 1 :]
        mask = shift_labels != IGNORE
        active_logits = shift_logits[mask]
        active_labels = shift_labels[mask]
        n_tok = int(active_labels.numel())
        if n_tok == 0:
            return active_logits.float().sum(), 1
        # Chunk float32 log_softmax along completion tokens so even a 4,000-token completion
        # never materializes a multi-GiB (N, 248k) fp32 tensor on a 24 GiB GPU.
        chunk_sz = 256
        total_logp = None
        for i in range(0, n_tok, chunk_sz):
            lp_chunk = F.log_softmax(active_logits[i : i + chunk_sz].float(), dim=-1)
            tok_lp = lp_chunk.gather(-1, active_labels[i : i + chunk_sz].unsqueeze(-1)).squeeze(-1).sum()
            total_logp = tok_lp if total_logp is None else (total_logp + tok_lp)
        return total_logp, n_tok

    def _vision_inputs_for_pair(self, pair: TokenizedPair) -> dict[str, Any] | None:
        del pair
        return None

    def _ref_logp(
        self,
        ids: list[int],
        spans: list[tuple[int, int]],
        *,
        vision_kwargs: dict[str, Any] | None = None,
    ) -> tuple[float, int]:
        torch = self.torch
        with torch.no_grad():
            if self.has_ref_adapter:
                self.model.set_adapter("ref")
                try:
                    lp, n = self._sequence_logp(ids, spans, vision_kwargs=vision_kwargs)
                    return float(lp.item()), n
                finally:
                    self.model.set_adapter("policy")
            else:
                with self.model.disable_adapter():
                    lp, n = self._sequence_logp(ids, spans, vision_kwargs=vision_kwargs)
                    return float(lp.item()), n

    def _dpo_grads(
        self,
        pol_c_val: float,
        pol_r_val: float,
        ref_c: float,
        ref_r: float,
        len_c: int,
        len_r: int,
    ) -> tuple[float, float, dict[str, float]]:
        cfg = self.cfg
        metrics = compute_dpo_metrics(
            pol_c_val,
            pol_r_val,
            ref_c,
            ref_r,
            beta=cfg.beta,
            loss_type=cfg.loss_type,
            simpo_gamma=cfg.simpo_gamma,
            chosen_len=len_c,
            rejected_len=len_r,
            sft_alpha=cfg.sft_alpha,
        )
        if cfg.loss_type == "simpo":
            logits = metrics["margin"] - cfg.beta * cfg.simpo_gamma
            sig_neg = 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, logits))))
            d_pol_c = -(cfg.beta / max(1, len_c)) * sig_neg
            d_pol_r = +(cfg.beta / max(1, len_r)) * sig_neg
        else:
            logits = metrics["margin"]
            sig_neg = 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, logits))))
            d_pol_c = -cfg.beta * sig_neg
            d_pol_r = +cfg.beta * sig_neg
        if cfg.sft_alpha:
            d_pol_c -= cfg.sft_alpha / max(1, len_c)
        return d_pol_c, d_pol_r, metrics

    def forward_backward_pair(self, pair: TokenizedPair, scale: float) -> dict[str, float]:
        """Split-backward DPO: frees chosen's activation graph before running rejected."""
        torch = self.torch
        cfg = self.cfg
        v_kwargs = self._vision_inputs_for_pair(pair)
        if cfg.loss_type == "simpo":
            ref_c, ref_r = 0.0, 0.0
        else:
            ref_c, _ = self._ref_logp(pair.chosen_ids, pair.chosen_spans, vision_kwargs=v_kwargs)
            ref_r, _ = self._ref_logp(pair.rejected_ids, pair.rejected_spans, vision_kwargs=v_kwargs)

        # Pass 1 (no_grad): exact scalar policy log-probs -> exact analytic chain-rule weights.
        with torch.no_grad():
            pol_c_t, len_c = self._sequence_logp(pair.chosen_ids, pair.chosen_spans, vision_kwargs=v_kwargs)
            pol_r_t, len_r = self._sequence_logp(pair.rejected_ids, pair.rejected_spans, vision_kwargs=v_kwargs)
            pol_c_val, pol_r_val = float(pol_c_t.item()), float(pol_r_t.item())

        d_pol_c, d_pol_r, metrics = self._dpo_grads(pol_c_val, pol_r_val, ref_c, ref_r, len_c, len_r)

        # Pass 2 & 3: backward one sequence at a time so peak VRAM stays at 1x sequence length.
        try:
            pol_c, _ = self._sequence_logp(pair.chosen_ids, pair.chosen_spans, vision_kwargs=v_kwargs)
            (pol_c * (d_pol_c * scale)).backward()
            del pol_c

            pol_r, _ = self._sequence_logp(pair.rejected_ids, pair.rejected_spans, vision_kwargs=v_kwargs)
            (pol_r * (d_pol_r * scale)).backward()
            del pol_r
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                metrics["oom_skipped"] = 1.0
                return metrics
            raise

        return metrics

    def eval_pair(self, pair: TokenizedPair) -> dict[str, float]:
        self.model.eval()
        try:
            with self.torch.no_grad():
                v_kwargs = self._vision_inputs_for_pair(pair)
                if self.cfg.loss_type == "simpo":
                    ref_c, ref_r = 0.0, 0.0
                else:
                    ref_c, _ = self._ref_logp(pair.chosen_ids, pair.chosen_spans, vision_kwargs=v_kwargs)
                    ref_r, _ = self._ref_logp(pair.rejected_ids, pair.rejected_spans, vision_kwargs=v_kwargs)
                pol_c_t, len_c = self._sequence_logp(pair.chosen_ids, pair.chosen_spans, vision_kwargs=v_kwargs)
                pol_r_t, len_r = self._sequence_logp(pair.rejected_ids, pair.rejected_spans, vision_kwargs=v_kwargs)
                _, _, metrics = self._dpo_grads(
                    float(pol_c_t.item()), float(pol_r_t.item()), ref_c, ref_r, len_c, len_r
                )
                return metrics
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
        if self.has_ref_adapter:
            # Save ONLY the "policy" adapter flat into d/ so quantize.py loads it directly.
            tmp = d.parent / f".tmp-policy-{os.getpid()}"
            if tmp.exists():
                shutil.rmtree(tmp)
            self.model.save_pretrained(str(tmp), selected_adapters=["policy"])
            src = tmp / "policy" if (tmp / "policy").is_dir() else tmp
            for item in src.iterdir():
                dest = d / item.name
                if dest.exists():
                    dest.unlink() if dest.is_file() else shutil.rmtree(dest)
                shutil.move(str(item), str(dest))
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            self.model.save_pretrained(str(d))

    def save_checkpoint(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.save_adapter(d / "adapter")
        self.torch.save(self.opt.state_dict(), d / "optimizer.pt")

    def restore_checkpoint(self, d: Path) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        weights = load_file(str(d / "adapter" / "adapter_model.safetensors"))
        if self.has_ref_adapter:
            set_peft_model_state_dict(self.model, weights, adapter_name="policy")
        else:
            set_peft_model_state_dict(self.model, weights)
        self.opt.load_state_dict(self.torch.load(d / "optimizer.pt", map_location="cpu", weights_only=False))

    def peak_memory_gb(self) -> float | None:
        if self.torch and self.torch.cuda.is_available():
            return round(self.torch.cuda.max_memory_allocated() / 2**30, 2)
        return None


class UnslothVisionDPOBackend(UnslothDPOBackend):
    """Multimodal Vision DPO backend (`FastVisionModel` + `AutoProcessor`).

    Freezes the vision tower (`visual.*`) by default and applies dual-adapter
    LoRA (`policy` + frozen `ref`) to the multimodal projector and LLM layers,
    reusing the exact same split-backward + chunked log_softmax loop.
    Supports mixed batches of text-only (`dpo-pair/1`) and multimodal
    (`dpo-pair-vision/1`) pairs seamlessly.
    """

    def __init__(self, cfg: DPOConfig) -> None:
        super().__init__(cfg)
        self.processor: Any = None
        self.vision_param_counts: tuple[int, int] = (0, 0)

    def load(self, max_seq: int) -> None:
        import unsloth  # noqa: F401
        import torch
        from transformers import AutoProcessor
        from unsloth import FastVisionModel

        self.torch = torch
        cfg = self.cfg
        model, tokenizer = FastVisionModel.from_pretrained(
            model_name=cfg.base_model,
            revision=cfg.base_revision,
            load_in_4bit=(cfg.load == "4bit"),
            use_gradient_checkpointing=cfg.gradient_checkpointing,
        )
        try:
            self.processor = AutoProcessor.from_pretrained(cfg.base_model, revision=cfg.base_revision)
        except Exception:
            self.processor = tokenizer

        if cfg.init_adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, cfg.init_adapter, adapter_name="policy", is_trainable=True)
            if cfg.loss_type != "simpo":
                model.load_adapter(cfg.init_adapter, adapter_name="ref", is_trainable=False)
                self.has_ref_adapter = True
            model.set_adapter("policy")
            if cfg.gradient_checkpointing:
                model.gradient_checkpointing_enable()
        else:
            model = FastVisionModel.get_peft_model(
                model,
                finetune_vision_layers=(not cfg.freeze_vision_tower),
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                r=cfg.r,
                lora_alpha=cfg.alpha,
                lora_dropout=cfg.dropout,
                bias="none",
                random_state=cfg.seed,
                max_seq_length=max_seq,
            )
            self.has_ref_adapter = False

        if cfg.freeze_vision_tower:
            self.vision_param_counts = freeze_vision_parameters(model)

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

    def _vision_inputs_for_pair(self, pair: TokenizedPair) -> dict[str, Any] | None:
        if not pair.image_paths or self.processor is None:
            return None
        from PIL import Image

        device = next(self.model.parameters()).device
        pil_images = []
        for raw_path in pair.image_paths:
            p = Path(raw_path)
            if not p.is_file():
                raise DataError(f"pair {pair.pair_id}: missing screenshot file {p}")
            with Image.open(p) as im:
                pil_images.append(im.convert("RGB"))
        processed = self.processor(images=pil_images, text="", return_tensors="pt")
        out: dict[str, Any] = {}
        for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
            val = processed.get(key) if isinstance(processed, dict) else getattr(processed, key, None)
            if val is not None:
                out[key] = val.to(device)
        return out or None


def _parse_stop_at(stop_at: str | None) -> float | None:
    if not stop_at:
        return None
    return datetime.fromisoformat(stop_at).timestamp()


def _check_disk_floor(out_dir: Path, min_free_gib: float) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(out_dir).free / (2**30)
    if free_gib < min_free_gib:
        raise RuntimeError(f"disk free {free_gib:.2f} GiB < required floor {min_free_gib:.2f} GiB")
    return round(free_gib, 2)


def run_training(
    cfg: DPOConfig,
    train_pairs: list[TokenizedPair],
    val_pairs: list[TokenizedPair],
    backend: DPOBackend,
    out_dir: Path,
    *,
    is_max_derived: bool,
    approvals: list[str],
    data_path: Path,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute the DPO training loop with logging, evals, checkpoints, and stop-at support."""
    if not train_pairs:
        raise DataError("no training pairs survived max_seq filter")

    rng = random.Random(cfg.seed)
    pairs = list(train_pairs)
    if cfg.smoke:
        rng.shuffle(pairs)
        pairs = pairs[: min(len(pairs), cfg.smoke_examples)]

    order: list[int] = []
    for _ in range(cfg.epochs):
        idxs = list(range(len(pairs)))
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
    stop_ts = _parse_stop_at(cfg.stop_at)
    last_save_ts = time.monotonic()
    stopped_early = False
    step_metrics: list[dict[str, float]] = []

    def _write_beacon_state(step_num: int, status: str) -> None:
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
        # Keep manifest.json status readable by gym_status.py during live training.
        live_manifest = {
            "schema": POLICY.TRAIN_MANIFEST_SCHEMA,
            "trainer": "train_dpo.py",
            "status": status,
            "epochs_done": list(range(1, cfg.epochs + 1)) if status == "done" else [],
        }
        live_manifest.update(POLICY.policy_fields(is_max_derived))
        (out_dir / "manifest.json").write_text(json.dumps(live_manifest, indent=2) + "\n", encoding="utf-8")

    _write_beacon_state(start_step, "running")

    def _run_val(step_num: int) -> dict[str, Any] | None:
        if not val_pairs:
            return None
        agg: dict[str, float] = {"loss": 0.0, "margin": 0.0, "acc": 0.0}
        for vp in val_pairs:
            m = backend.eval_pair(vp)
            agg["loss"] += m["loss"]
            agg["margin"] += m["margin"]
            agg["acc"] += m["acc"]
        n = len(val_pairs)
        rec = {
            "step": step_num,
            "val_loss": round(agg["loss"] / n, 5),
            "val_margin": round(agg["margin"] / n, 5),
            "val_acc": round(agg["acc"] / n, 4),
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
        agg = {"loss": 0.0, "dpo_loss": 0.0, "nll": 0.0, "reward_chosen": 0.0, "reward_rejected": 0.0, "margin": 0.0, "acc": 0.0}
        for idx in batch_idxs:
            m = backend.forward_backward_pair(pairs[idx], scale)
            for k in agg:
                agg[k] += m[k] * scale

        lr = lr_at(step_idx, total_steps, warmup_steps, cfg.lr)
        grad_norm = backend.step(lr)

        row_log: dict[str, Any] = {
            "step": step_idx + 1,
            "lr": lr,
            "grad_norm": round(grad_norm, 5),
            **{k: round(v, 5) for k, v in agg.items()},
            "peak_mem_gb": backend.peak_memory_gb(),
        }
        step_metrics.append(agg)

        if cfg.eval_every > 0 and ((step_idx + 1) % cfg.eval_every == 0 or step_idx + 1 == total_steps):
            val_rec = _run_val(step_idx + 1)
            if val_rec:
                row_log.update(val_rec)

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(row_log) + "\n")
        now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps({"step": step_idx + 1, "loss": round(agg["loss"], 5), "at": now_iso}) + "\n")
        _write_beacon_state(step_idx + 1, "running")

        now_mono = time.monotonic()
        need_save = (
            (cfg.save_every_steps > 0 and (step_idx + 1) % cfg.save_every_steps == 0)
            or (cfg.save_every_minutes > 0 and (now_mono - last_save_ts) >= cfg.save_every_minutes * 60.0)
        )
        if need_save:
            backend.save_checkpoint(ckpt_dir)
            step_ckpt = out_dir / f"checkpoint-{step_idx + 1}"
            backend.save_adapter(step_ckpt)
            state_path.write_text(json.dumps({"step": step_idx + 1, "total_steps": total_steps}, indent=2) + "\n", encoding="utf-8")
            last_save_ts = now_mono

    final_adapter = adapter_dir(out_dir, is_max_derived)
    backend.save_adapter(final_adapter)
    final_status = "stopped" if stopped_early else "done"
    _write_beacon_state(start_step + len(step_metrics), final_status)

    has_vision_on_prem = any(p.on_prem_only or p.is_vision for p in pairs) or any(
        p.on_prem_only or p.is_vision for p in val_pairs
    )
    manifest: dict[str, Any] = {
        "schema": POLICY.TRAIN_MANIFEST_SCHEMA,
        "trainer": "train_dpo.py",
        "status": final_status,
        "epochs_done": [] if stopped_early else list(range(1, cfg.epochs + 1)),
        "loss_type": cfg.loss_type,
        "vision": bool(cfg.vision or has_vision_on_prem),
        "freeze_vision_tower": cfg.freeze_vision_tower,
        "base_model": cfg.base_model,
        "base_revision": cfg.base_revision,
        "init_adapter": cfg.init_adapter,
        "data": {
            "path": str(data_path),
            "n_train": len(pairs),
            "n_val": len(val_pairs),
            "n_vision_train": sum(1 for p in pairs if p.is_vision),
            "n_text_train": sum(1 for p in pairs if not p.is_vision),
        },
        "adapter_dir": str(final_adapter),
        "config": dataclasses.asdict(cfg),
        "steps_completed": start_step + len(step_metrics),
        "total_steps": total_steps,
        "stopped_early": stopped_early,
        "final_metrics": step_metrics[-1] if step_metrics else None,
        "val_history": val_history,
        "approvals": list(approvals) if is_max_derived else [],
    }
    manifest.update(POLICY.policy_fields(is_max_derived, vision_on_prem=has_vision_on_prem))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (final_adapter / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unsloth dual-adapter LoRA DPO / SimPO trainer for Prometheus.")
    ap.add_argument("--data", required=True, type=Path, help="dpo-train.jsonl (text or mixed text + dpo-pair-vision/1)")
    ap.add_argument("--val", type=Path, default=None, help="Optional dpo-val.jsonl")
    ap.add_argument("--tokenizer-dir", type=Path, default=None, help="Student tokenizer directory (verifies exact spans)")
    ap.add_argument("--base-model", default="", help="Local staged base model directory")
    ap.add_argument("--base-revision", default=None, help="Pinned base model commit SHA")
    ap.add_argument("--init-adapter", type=Path, default=None, help="SFT adapter dir (loaded as both policy + frozen ref)")
    ap.add_argument("--out", required=True, type=Path, help="Output run directory")
    ap.add_argument("--loss-type", choices=["sigmoid", "simpo"], default="sigmoid")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--simpo-gamma", type=float, default=0.5)
    ap.add_argument("--sft-alpha", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=32)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every-steps", type=int, default=100)
    ap.add_argument("--save-every-minutes", type=float, default=60.0)
    ap.add_argument("--min-free-gib", type=float, default=6.0)
    ap.add_argument("--stop-at", default=None, help="ISO timestamp for clean overnight Gym window stop")
    ap.add_argument("--vision", action="store_true", help="Enable multimodal FastVisionModel + AutoProcessor DPO")
    ap.add_argument("--freeze-vision-tower", dest="freeze_vision_tower", action="store_true", default=True, help="Freeze visual.* encoder weights (default)")
    ap.add_argument("--no-freeze-vision-tower", dest="freeze_vision_tower", action="store_false", help="Allow finetuning visual.* encoder weights")
    ap.add_argument("--image-root", type=Path, default=None, help="Base directory for resolving content-addressed screenshot paths")
    ap.add_argument("--dry-run", action="store_true", help="Validate data, masks, and policy without GPU or torch")
    ap.add_argument("--smoke", action="store_true", help="Short 200-pair / 50-step smoke run")
    ap.add_argument("--resume", action="store_true", help="Resume from <out>/checkpoints/latest")
    ap.add_argument("--i-have-operator-approval-for-max-derived-data", action="store_true", dest="max_approved")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = COMMON.read_jsonl(args.data)
    val_rows = COMMON.read_jsonl(args.val) if args.val else []

    try:
        is_max, approvals = check_max_derived_guard(
            rows,
            args.data,
            args.out,
            operator_approved=args.max_approved,
            dry_run=args.dry_run,
            init_adapter=args.init_adapter,
        )
    except UsageError as exc:
        print(f"[train_dpo] ERROR: {exc}", file=sys.stderr)
        return 3

    encoder = None
    if args.tokenizer_dir is not None:
        rnd = COMMON.load_render()
        encoder = rnd.HFTokenizer(args.tokenizer_dir / "tokenizer.json")

    image_root = args.image_root or args.data.parent
    train_pairs, train_counts = prepare_pairs(rows, encoder, max_seq=args.max_seq, image_root=image_root)
    val_pairs, val_counts = (
        prepare_pairs(val_rows, encoder, max_seq=args.max_seq, image_root=image_root)
        if val_rows
        else ([], {"total": 0, "kept": 0, "text_pairs": 0, "vision_pairs": 0})
    )
    has_vision_pairs = bool(train_counts.get("vision_pairs") or val_counts.get("vision_pairs"))
    use_vision = bool(args.vision or has_vision_pairs)

    cfg = DPOConfig(
        base_model=args.base_model,
        base_revision=args.base_revision,
        init_adapter=str(args.init_adapter) if args.init_adapter else None,
        loss_type=args.loss_type,
        beta=args.beta,
        simpo_gamma=args.simpo_gamma,
        sft_alpha=args.sft_alpha,
        lr=args.lr,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        max_seq=args.max_seq,
        r=args.r,
        alpha=args.alpha,
        seed=args.seed,
        eval_every=args.eval_every,
        save_every_steps=args.save_every_steps,
        save_every_minutes=args.save_every_minutes,
        min_free_gib=args.min_free_gib,
        stop_at=args.stop_at,
        smoke=args.smoke,
        vision=use_vision,
        freeze_vision_tower=args.freeze_vision_tower,
        image_root=str(image_root),
    )

    if args.dry_run:
        lengths = [p.max_len for p in train_pairs]
        missing_images = sum(
            1 for p in train_pairs for img_p in p.image_paths if not Path(img_p).is_file()
        )
        summary = {
            "mode": "dry-run",
            "data": str(args.data),
            "max_derived": is_max,
            "on_prem_only": has_vision_pairs,
            "vision": cfg.vision,
            "freeze_vision_tower": cfg.freeze_vision_tower,
            "missing_images": missing_images,
            "adapter_dir": str(adapter_dir(args.out, is_max)),
            "train_counts": train_counts,
            "val_counts": val_counts,
            "token_stats": {
                "min": min(lengths) if lengths else 0,
                "median": sorted(lengths)[len(lengths) // 2] if lengths else 0,
                "max": max(lengths) if lengths else 0,
            },
            "estimated_steps": max(1, (len(train_pairs) * cfg.epochs) // max(1, cfg.grad_accum)),
            "loss_type": cfg.loss_type,
            "beta": cfg.beta,
            "lr": cfg.lr,
            "init_adapter": cfg.init_adapter,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if not cfg.base_model:
        print("[train_dpo] ERROR: --base-model is required outside --dry-run", file=sys.stderr)
        return 2
    if encoder is None:
        print(
            "[train_dpo] ERROR: --tokenizer-dir is required outside --dry-run (never train on placeholder token IDs)",
            file=sys.stderr,
        )
        return 2

    backend: UnslothDPOBackend = UnslothVisionDPOBackend(cfg) if cfg.vision else UnslothDPOBackend(cfg)
    manifest = run_training(
        cfg,
        train_pairs,
        val_pairs,
        backend,
        args.out,
        is_max_derived=is_max,
        approvals=approvals,
        data_path=args.data,
        resume=args.resume,
    )
    print(json.dumps({"status": "ok", "steps": manifest["steps_completed"], "adapter_dir": manifest["adapter_dir"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
