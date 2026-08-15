"""cachemux — one wrapper for LLM context caching across providers.

    from openai import OpenAI
    from cachemux import cachemux

    client = cachemux(OpenAI())
    ...
    print(client.report(base_input_per_mtok=2.50))

Wrapping observes: calls are timed, cache usage is recorded, and the prompt's
block structure is profiled so the report can say which part of it is stopping
the cache from working.
"""
from importlib.metadata import version
from typing import Any, Optional

from .analysis import Block, PrefixProfile, blocks_for, diagnose, estimate_reuse, explain
from .core import Call, Recorder, wrap
from .economics import Pricing, Verdict, break_even_reads, pricing_for, should_cache
from .providers import Usage, detect_provider, minimum_tokens

# Single-sourced from pyproject.toml via the installed package metadata, so
# the version is bumped in exactly one place.
__version__ = version("cachemux")

__all__ = [
    "cachemux",
    # observation
    "Recorder", "Call", "Usage",
    # analysis
    "Block", "PrefixProfile", "blocks_for", "estimate_reuse", "diagnose", "explain",
    # economics
    "Pricing", "Verdict", "pricing_for", "should_cache", "break_even_reads",
    # providers
    "detect_provider", "minimum_tokens",
    "__version__",
]


def cachemux(client: Any, recorder: Optional[Recorder] = None, auto: bool = True) -> Any:
    """Wrap an LLM client so caching is measured and, by default, set up.

    Once measurement says caching pays, requests get it on the way out: a
    cache_control breakpoint on Anthropic, a pinned prompt_cache_key on OpenAI,
    and a rented explicit cache on Gemini (only when renting beats the implicit
    caching Gemini already does for free). Pass auto=False to only observe.

    Returns the client unchanged if its SDK is not recognised. Pass a shared
    `Recorder` to aggregate several clients into one view.
    """
    return wrap(client, recorder, auto)
