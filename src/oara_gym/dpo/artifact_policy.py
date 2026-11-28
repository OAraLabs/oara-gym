"""Minimal provenance & privacy-tag helpers for OAra Gym training runs.

Keeps private/operator-approved artifacts explicitly tagged so publish or upload
steps can inspect manifest metadata without embedding hardcoded vendor rules.
"""

from __future__ import annotations

from typing import Any

TAG = "max-derived"
TRAIN_MANIFEST_SCHEMA = "distill-train-manifest/1"


def tags_for(private: bool) -> list[str]:
    return [TAG] if private else []


def policy_fields(private: bool) -> dict[str, Any]:
    """Standard provenance fields recorded in dataset and run manifests."""
    return {
        "max_derived": bool(private),
        "tags": tags_for(private),
        "private": bool(private),
        "publish": "private-only" if private else "check-before-publish",
    }


def approval_record(ref: str | None) -> dict[str, Any]:
    """Record explicit operator approval metadata verbatim when provided."""
    allowed = isinstance(ref, str) and bool(ref.strip())
    return {
        "allowed": allowed,
        "approval": ref.strip() if allowed else None,
    }
