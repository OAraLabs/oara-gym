"""Statistical gating helpers for OAra Gym candidate evaluation.

Stdlib-only: computes Wilson score confidence intervals, paired bootstrap delta
intervals, and deterministic pass/fail gate verdicts comparing a candidate model
against a baseline across arbitrary named metrics.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class GateRule:
    """One pass/fail gate condition for a metric."""

    metric: str
    min_value: float | None = None
    max_value: float | None = None
    min_delta: float | None = None
    max_regression: float | None = None
    require_ci_positive: bool = False


@dataclass(frozen=True)
class MetricSummary:
    metric: str
    n: int
    candidate: float
    baseline: float | None = None
    delta: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    passed: bool = True
    reasons: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "n": self.n,
            "candidate": round(self.candidate, 6),
            "baseline": round(self.baseline, 6) if self.baseline is not None else None,
            "delta": round(self.delta, 6) if self.delta is not None else None,
            "ci_low": round(self.ci_low, 6) if self.ci_low is not None else None,
            "ci_high": round(self.ci_high, 6) if self.ci_high is not None else None,
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateVerdict:
    passed: bool
    metrics: tuple[MetricSummary, ...] = field(default_factory=tuple)
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "oara-gym-gate-verdict/1",
            "passed": self.passed,
            "reasons": list(self.reasons),
            "metrics": [m.as_dict() for m in self.metrics],
        }


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion (default 95%)."""
    if total <= 0:
        return (0.0, 1.0)
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for ``mean(candidate - baseline)``.

    Returns ``(mean_delta, ci_low, ci_high)``.
    """
    if len(baseline) != len(candidate):
        raise ValueError(f"paired sequences differ in length: {len(baseline)} vs {len(candidate)}")
    n = len(baseline)
    if n == 0:
        return (0.0, 0.0, 0.0)
    diffs = [float(c) - float(b) for b, c in zip(baseline, candidate)]
    point = sum(diffs) / n
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(max(100, n_resamples)):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * len(means))))
    hi_idx = min(len(means) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(means))) - 1)
    return (point, means[lo_idx], means[hi_idx])


def evaluate_gates(
    candidate_scores: dict[str, Sequence[float]],
    rules: Sequence[GateRule],
    *,
    baseline_scores: dict[str, Sequence[float]] | None = None,
    n_resamples: int = 2000,
    seed: int = 42,
) -> GateVerdict:
    """Evaluate all *rules* against per-item candidate (and optional baseline) scores."""
    base_map = baseline_scores or {}
    summaries: list[MetricSummary] = []
    all_reasons: list[str] = []

    for rule in rules:
        c_vals = candidate_scores.get(rule.metric)
        if not c_vals:
            reason = f"{rule.metric}: missing candidate scores"
            summaries.append(MetricSummary(rule.metric, 0, 0.0, passed=False, reasons=(reason,)))
            all_reasons.append(reason)
            continue

        n = len(c_vals)
        c_mean = sum(float(x) for x in c_vals) / n
        b_vals = base_map.get(rule.metric)
        b_mean: float | None = None
        delta: float | None = None
        ci_low: float | None = None
        ci_high: float | None = None

        if b_vals is not None and len(b_vals) == n:
            b_mean = sum(float(x) for x in b_vals) / n
            delta, ci_low, ci_high = paired_bootstrap_ci(
                b_vals, c_vals, n_resamples=n_resamples, seed=seed
            )
        elif all(x in (0, 1, 0.0, 1.0, False, True) for x in c_vals):
            ci_low, ci_high = wilson_ci(int(sum(1 for x in c_vals if x)), n)

        reasons: list[str] = []
        if rule.min_value is not None and c_mean < rule.min_value:
            reasons.append(f"{rule.metric}: {c_mean:.4f} < min_value {rule.min_value:.4f}")
        if rule.max_value is not None and c_mean > rule.max_value:
            reasons.append(f"{rule.metric}: {c_mean:.4f} > max_value {rule.max_value:.4f}")
        if rule.min_delta is not None:
            if delta is None:
                reasons.append(f"{rule.metric}: missing paired baseline for min_delta")
            elif delta < rule.min_delta:
                reasons.append(f"{rule.metric}: delta {delta:+.4f} < min_delta {rule.min_delta:+.4f}")
        if rule.max_regression is not None:
            if delta is None:
                reasons.append(f"{rule.metric}: missing paired baseline for max_regression")
            elif delta < -abs(rule.max_regression):
                reasons.append(
                    f"{rule.metric}: regression {delta:+.4f} exceeds -{abs(rule.max_regression):.4f}"
                )
        if rule.require_ci_positive:
            if ci_low is None or delta is None:
                reasons.append(f"{rule.metric}: missing paired CI for require_ci_positive")
            elif ci_low <= 0.0:
                reasons.append(f"{rule.metric}: paired 95% CI lower bound {ci_low:+.4f} <= 0")

        ok = not reasons
        summaries.append(
            MetricSummary(
                metric=rule.metric,
                n=n,
                candidate=c_mean,
                baseline=b_mean,
                delta=delta,
                ci_low=ci_low,
                ci_high=ci_high,
                passed=ok,
                reasons=tuple(reasons),
            )
        )
        all_reasons.extend(reasons)

    return GateVerdict(
        passed=not all_reasons,
        metrics=tuple(summaries),
        reasons=tuple(all_reasons),
    )
