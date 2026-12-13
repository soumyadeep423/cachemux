"""Prefix stability analysis and drift diagnosis."""
from .drift import Drift, diagnose, explain
from .prefix import Block, PrefixProfile, blocks_for, estimate_reuse, family_reuse

__all__ = [
    "Block", "PrefixProfile", "blocks_for", "estimate_reuse", "family_reuse",
    "Drift", "diagnose", "explain",
]
