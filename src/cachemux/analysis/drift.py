"""Why the hit rate dropped.

A dashboard can tell you caching stopped working. It cannot tell you which part
of the prompt rotated the cache key, which is the only fact that leads to a fix.
Comparing two windows of traffic block by block answers that directly.
"""
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from .prefix import Block, PrefixProfile


@dataclass(frozen=True)
class Drift:
    """A block whose content changed between two windows of traffic."""

    position: int
    label: str
    before: str
    after: str
    tokens_lost_after_here: int


def _majority_block(sequences: list, position: int) -> Optional[Block]:
    """The most common block at a position, so one odd request in a window
    cannot masquerade as the whole window having changed."""
    counts = Counter(s[position].digest for s in sequences if len(s) > position)
    if not counts:
        return None
    digest = counts.most_common(1)[0][0]
    for s in sequences:
        if len(s) > position and s[position].digest == digest:
            return s[position]
    return None


def diagnose(before: PrefixProfile, after: PrefixProfile) -> list[Drift]:
    """Name the blocks that started differing between two windows.

    Each window is represented by its majority block per position, not by its
    first request, so within-window noise does not decide the comparison.
    """
    if not before.sequences or not after.sequences:
        return []

    length = min(
        min(len(s) for s in before.sequences),
        min(len(s) for s in after.sequences),
    )
    drifts = []
    for i in range(length):
        old, new = _majority_block(before.sequences, i), _majority_block(after.sequences, i)
        if old is None or new is None or old.digest == new.digest:
            continue
        drifts.append(
            Drift(
                position=i,
                label=old.label,
                before=old.digest,
                after=new.digest,
                tokens_lost_after_here=sum(b.tokens for b in after.sequences[0][i:]),
            )
        )
    return drifts


def explain(drifts: list[Drift]) -> str:
    """The first drift is the one that matters: it voids everything after it."""
    if not drifts:
        return "No prefix change detected between the two windows."
    first = drifts[0]
    lines = [
        f"Cache prefix changed at block {first.position} ({first.label}).",
        f"  {first.before} -> {first.after}",
        f"  ~{first.tokens_lost_after_here} tokens stopped being cacheable from this point.",
    ]
    if len(drifts) > 1:
        lines.append(
            f"  ({len(drifts) - 1} later block(s) also changed, but this one comes first.)"
        )
    return "\n".join(lines)
