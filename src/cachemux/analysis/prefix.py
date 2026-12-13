"""Finding the stable prefix.

Every provider caches by exact prefix match: the cache survives only up to the
first byte that differs from last time. So the question that decides whether
caching works at all is not "what is my hit rate" but "how far into the request
does the content stay identical, and what is stopping it going further".

Requests are reduced to an ordered list of blocks and hashed individually, which
turns that question into a comparison over hash sequences.
"""
import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

from ..providers import GOOGLE, OPENAI, dig

# Tokens are estimated from characters so the package stays dependency-free.
# Roughly 4 characters per token for English prose.
CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class Block:
    """One addressable chunk of a request, in prompt order."""

    label: str
    text: str
    # Derived from `text` once, at construction. They used to be properties,
    # which re-hashed the whole text on every comparison against history.
    digest: str = ""
    tokens: int = 0

    def __post_init__(self) -> None:
        if not self.digest:
            digest = hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]
            object.__setattr__(self, "digest", digest)
        if not self.tokens:
            object.__setattr__(self, "tokens", max(1, len(self.text) // CHARS_PER_TOKEN))

    def stripped(self) -> "Block":
        """The same block without its text: all that history needs to keep."""
        return Block(self.label, "", self.digest, self.tokens)


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def blocks_for(provider: str, kwargs: dict) -> list[Block]:
    """Split a request into blocks, ordered the way the provider builds the prompt.

    Tools come before the system prompt, which comes before messages. That is
    Anthropic's documented cache hierarchy and it matches how the other two
    assemble a prefix, so one ordering serves all three.
    """
    blocks: list[Block] = []

    # Each tool is its own block, so one tool changing does not look like the
    # entire tool array changing.
    for i, tool in enumerate(kwargs.get("tools") or []):
        blocks.append(Block(f"tool[{i}]", _stringify(tool)))

    if provider == GOOGLE:
        # `config` may be a GenerateContentConfig object or a plain dict; dig
        # handles both, where getattr would silently miss the dict form.
        system = dig(kwargs.get("config"), ("system_instruction",))
        if system:
            blocks.append(Block("system", _stringify(system)))
        contents = kwargs.get("contents")
        # google-genai accepts a bare string here; enumerating it would split
        # the prompt into one block per character (found on live traffic).
        if isinstance(contents, str):
            blocks.append(Block("contents", contents))
        else:
            for i, item in enumerate(contents or []):
                blocks.append(Block(f"contents[{i}]", _stringify(item)))
        return blocks

    system = kwargs.get("system") or kwargs.get("system_instruction")
    if system:
        if isinstance(system, list):
            for i, part in enumerate(system):
                blocks.append(Block(f"system[{i}]", _stringify(part)))
        else:
            blocks.append(Block("system", _stringify(system)))

    for i, message in enumerate(kwargs.get("messages") or []):
        # OpenAI carries the system prompt as messages[0]; label it as such so
        # a report reads the same whichever provider produced it.
        role = message.get("role") if isinstance(message, dict) else None
        label = "system" if provider == OPENAI and i == 0 and role == "system" else f"messages[{i}]"
        blocks.append(Block(label, _stringify(message)))

    return blocks


@dataclass
class PrefixProfile:
    """Accumulates block sequences across requests to expose prefix stability."""

    sequences: list[list[Block]] = field(default_factory=list)
    # One timestamp per sequence: caches expire, so reuse is only reuse if it
    # happens while the cache entry is still alive.
    times: list[float] = field(default_factory=list)
    # A sliding window, not a full history: a long-running server would
    # otherwise grow without bound and get slower with every request.
    max_history: int = 256

    def add(self, blocks: list[Block]) -> None:
        # Digests and token counts only. The prompt text itself is never kept.
        self.sequences.append([b.stripped() for b in blocks])
        self.times.append(time.time())
        extra = len(self.sequences) - self.max_history
        if extra > 0:
            del self.sequences[:extra]
            del self.times[:extra]

    @property
    def stable_blocks(self) -> int:
        """How many leading blocks were byte-identical across every request."""
        if len(self.sequences) < 2:
            return len(self.sequences[0]) if self.sequences else 0
        shortest = min(len(s) for s in self.sequences)
        for i in range(shortest):
            if len({s[i].digest for s in self.sequences}) > 1:
                return i
        return shortest

    @property
    def stable_tokens(self) -> int:
        """Estimated tokens in the cacheable prefix."""
        if not self.sequences:
            return 0
        return sum(b.tokens for b in self.sequences[0][: self.stable_blocks])

    def volatile_blocks(self) -> list[dict]:
        """Blocks inside the would-be prefix that differ between requests.

        Position matters more than count: a single volatile block early on voids
        everything after it, so fixing block 0 can be worth more than fixing the
        next twenty.
        """
        if len(self.sequences) < 2:
            return []
        shortest = min(len(s) for s in self.sequences)
        out = []
        for i in range(shortest):
            counts = Counter(s[i].digest for s in self.sequences)
            if len(counts) > 1:
                out.append(
                    {
                        "position": i,
                        "label": self.sequences[0][i].label,
                        "variants": len(counts),
                        "tokens_lost_after_here": sum(b.tokens for b in self.sequences[0][i:]),
                    }
                )
        return out

    def report(self) -> str:
        lines = [
            f"requests analysed : {len(self.sequences)}",
            f"stable prefix     : {self.stable_blocks} blocks, ~{self.stable_tokens} tokens",
        ]
        volatile = self.volatile_blocks()
        if not volatile:
            lines.append("volatile blocks   : none, the prefix is fully stable")
            return "\n".join(lines)

        lines.append("volatile blocks   :")
        for v in volatile:
            lines.append(
                f"  [{v['position']}] {v['label']}: {v['variants']} variants, "
                f"~{v['tokens_lost_after_here']} tokens uncacheable from here"
            )
        first = volatile[0]
        lines.append(
            f"\nfix [{first['position']}] {first['label']} first: it alone costs "
            f"~{first['tokens_lost_after_here']} tokens of cacheable prefix per request."
        )
        return "\n".join(lines)


def shared_prefix(a: list[Block], b: list[Block]) -> int:
    """How many leading blocks two requests have in common."""
    count = 0
    for x, y in zip(a, b):
        if x.digest != y.digest:
            break
        count += 1
    return count


def family_reuse(
    profile: PrefixProfile, blocks: list[Block], window_seconds: float = 300.0
) -> list[tuple[int, float]]:
    """For one outgoing request: which of its prefixes recent traffic reuses.

    Returns (prefix length in blocks, reuse count) pairs, longest prefix first.
    The reuse count is how often requests sharing at least that prefix arrived
    while a cache would still be warm, the same rule `estimate_reuse` applies.

    The question is asked per request on purpose. An app that runs many system
    prompts on one model (personas, tenants) has no prefix that is stable
    across all its traffic, yet each request still repeats its own family's
    prefix. Comparing a request with the requests that resemble it finds that.
    """
    overlaps = [
        (shared_prefix(sequence, blocks), seen)
        for sequence, seen in zip(profile.sequences, profile.times)
    ]
    out = []
    for length in sorted({n for n, _ in overlaps if n > 0}, reverse=True):
        times = [seen for n, seen in overlaps if n >= length]
        gaps = zip(times, times[1:])
        reuse = sum(1 for earlier, later in gaps if later - earlier <= window_seconds)
        out.append((length, float(reuse)))
    return out


def estimate_reuse(profile: PrefixProfile, window_seconds: float = 300.0) -> Optional[float]:
    """How many times the stable prefix was reused while a cache would be warm.

    Feeds `should_cache(expected_reads=...)`, so the caching decision comes from
    measured traffic rather than a guess. A repeat only counts if it arrived
    within `window_seconds` of the previous request: ten identical requests
    spread over a day never hit a five-minute cache. The default is Anthropic's
    5m TTL, the shortest of the three providers, so the estimate errs low.
    """
    if len(profile.sequences) < 2 or profile.stable_blocks == 0:
        return None
    gaps = zip(profile.times, profile.times[1:])
    return float(sum(1 for earlier, later in gaps if later - earlier <= window_seconds))
