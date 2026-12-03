"""Minimal provenance & privacy-tag helpers for OAra Gym training runs.

Keeps private/operator-approved artifacts explicitly tagged so publish or upload
steps can inspect manifest metadata without embedding hardcoded vendor rules.
"""

from __future__ import annotations

from typing import Any

TAG = "max-derived"
VISION_ON_PREM_TAG = "on-prem-visual-pii"
TRAIN_MANIFEST_SCHEMA = "distill-train-manifest/1"


def tags_for(private: bool, *, vision_on_prem: bool = False) -> list[str]:
    out: list[str] = []
    if private:
        out.append(TAG)
    if vision_on_prem:
        out.append(VISION_ON_PREM_TAG)
    return out


def policy_fields(private: bool, *, vision_on_prem: bool = False) -> dict[str, Any]:
    """Standard provenance fields recorded in dataset and run manifests."""
    locked = bool(private or vision_on_prem)
    return {
        "max_derived": bool(private),
        "on_prem_only": bool(vision_on_prem),
        "tags": tags_for(private, vision_on_prem=vision_on_prem),
        "private": locked,
        "publish": "private-only" if locked else "check-before-publish",
    }


def approval_record(ref: str | None) -> dict[str, Any]:
    """Record explicit operator approval metadata verbatim when provided."""
    allowed = isinstance(ref, str) and bool(ref.strip())
    return {
        "allowed": allowed,
        "approval": ref.strip() if allowed else None,
    }
