"""OpenAI: automatic caching, so the only lever is routing.

Caching fires on its own for prompts above the minimum and cannot be placed or
created by the caller. What the caller *can* do is pin `prompt_cache_key`, which
steers requests sharing a prefix to the same cache instead of scattering them
across servers that each hold a cold copy.

Docs (Aug 2026):
  Chat Completions  usage.prompt_tokens_details.cached_tokens / .cache_write_tokens
  Responses         usage.input_tokens_details.cached_tokens  / .cache_write_tokens
  minimum 1,024 tokens (1,024-2,048 on earlier models)
  writes cost 1.25x base input on GPT-5.6 and newer, and are free before that
"""
import hashlib
from typing import Any, Optional

from .base import Applied, Usage, first_int, match_minimum

NAME = "openai"

CALL_PATHS = [("chat", "completions", "create"), ("responses", "create")]

MINIMUMS = [("", 1024)]


def extract_usage(response: Any) -> Usage:
    return Usage(
        input_tokens=first_int(
            response, ("usage", "prompt_tokens"), ("usage", "input_tokens")
        ),
        output_tokens=first_int(
            response, ("usage", "completion_tokens"), ("usage", "output_tokens")
        ),
        cache_read_tokens=first_int(
            response,
            ("usage", "prompt_tokens_details", "cached_tokens"),
            ("usage", "input_tokens_details", "cached_tokens"),
        ),
        cache_write_tokens=first_int(
            response,
            ("usage", "prompt_tokens_details", "cache_write_tokens"),
            ("usage", "input_tokens_details", "cache_write_tokens"),
        ),
    )


def minimum_tokens(model: Optional[str]) -> int:
    return match_minimum(model, MINIMUMS, 1024)


def cache_key_for(blocks: list, stable: int) -> str:
    """Stable identifier for a prefix, used to pin routing."""
    joined = "|".join(b.digest for b in blocks[:stable])
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:32]


def apply(kwargs: dict, blocks: list, stable: int) -> Applied:
    """Pin prompt_cache_key to the stable prefix.

    Message order is deliberately left alone. Reordering would improve prefix
    stability and change what the model was asked, which is not a trade a cache
    is allowed to make on the caller's behalf.
    """
    if stable <= 0:
        return Applied(False, "nothing stable to cache", kwargs)
    if kwargs.get("prompt_cache_key"):
        return Applied(False, "caller already set prompt_cache_key", kwargs)

    return Applied(
        True,
        "pinned prompt_cache_key",
        {**kwargs, "prompt_cache_key": cache_key_for(blocks, stable)},
    )
