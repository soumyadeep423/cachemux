"""Prefix stability analysis and drift diagnosis."""
from .drift import Drift, diagnose, explain
from .prefix import (
    Block,
    PrefixProfile,
    blocks_for,
    estimate_reuse,
    family_reuse,
    shared_prefix,
)

__all__ = [
    "Block", "PrefixProfile", "blocks_for", "estimate_reuse", "family_reuse", "shared_prefix",
    "Drift", "diagnose", "explain",
]
