"""Gemini: the only provider where caching can lose money outright.

Implicit caching is free and automatic on 2.5 and newer, so an explicit cache
has to beat *that*, not merely beat no cache. An explicit cache is a rented
object billed per token-hour whether or not anyone reads it, which is how you
end up paying for caches nobody ever touched.

Docs (Aug 2026):
  usage_metadata.cached_content_token_count  (older SDKs)
  usage.total_cached_tokens                  (newer SDKs, hence both are tried)
  minimum 4,096 tokens on Gemini 3.x Flash, 2,048 on 2.5
  explicit cache TTL defaults to 1 hour when unset

Rent and reads both scale with the size of the prefix, so size cancels out and
one number decides everything: how many times an hour the cache is read. Rent
pays for itself above `storage ratio / 0.9` reads per hour it exists.
"""
import copy
from dataclasses import dataclass
from typing import Any, Optional

from .base import Applied, Usage, first_int, match_minimum, match_table

NAME = "google"

# Sync and async (`client.aio`), each in its plain and its streaming form.
CALL_PATHS = [
    ("models", "generate_content"),
    ("models", "generate_content_stream"),
    ("aio", "models", "generate_content"),
    ("aio", "models", "generate_content_stream"),
]

MINIMUMS = [
    ("gemini-3", 4096),
    ("gemini-2-5", 2048),
]

# What one hour of storage costs, relative to sending the same tokens once as
# plain input: (storage $ per MTok-hour) / (input $ per MTok). Reconciled
# against real billing: Gemini 3 Flash breaks even at 2.22 reads per rented
# hour and 2.5 Flash at 3.70, which are these ratios divided by 0.9.
STORAGE_RATIOS = [
    ("gemini-3-flash", 2.0),
    ("gemini-2-5-flash", 3.33),
]
# A model with no measured ratio is assumed expensive, so a rental there has to
# clear a high bar. Pass storage_per_mtok_hour to pricing_for() to set your own.
DEFAULT_STORAGE_RATIO = 4.0

# A short rental that renews while it is being read (see Recorder). Reuse is
# bursty: a prefix is either being hit right now or it is finished, so a fixed
# hour mostly pays rent on caches nobody will read again.
TTL_SECONDS = 600.0


def extract_usage(response: Any) -> Usage:
    # No write count exists: implicit caching is free, and explicit caches are
    # billed as storage per hour rather than per token written.
    return Usage(
        input_tokens=first_int(
            response,
            ("usage_metadata", "prompt_token_count"),
            ("usage", "prompt_token_count"),
        ),
        output_tokens=first_int(
            response,
            ("usage_metadata", "candidates_token_count"),
            ("usage", "candidates_token_count"),
        ),
        cache_read_tokens=first_int(
            response,
            ("usage_metadata", "cached_content_token_count"),
            ("usage_metadata", "total_cached_tokens"),
            ("usage", "total_cached_tokens"),
        ),
    )


def minimum_tokens(model: Optional[str]) -> int:
    return match_minimum(model, MINIMUMS, 2048)


def storage_ratio(model: Optional[str]) -> float:
    return match_table(model, STORAGE_RATIOS, DEFAULT_STORAGE_RATIO)


@dataclass(frozen=True)
class Plan:
    """Whether to rent an explicit cache, and for how long."""

    create: bool
    ttl_seconds: int
    reason: str


def plan(
    stable_tokens: int,
    model: Optional[str],
    expected_reads: float,
    reads_needed: Optional[float],
    reuse_window_hours: float,
) -> Plan:
    """Decide whether renting beats leaving it to implicit caching.

    TTL is set from the observed reuse window rather than the one-hour default,
    because rent accrues for the whole TTL regardless of traffic.
    """
    minimum = minimum_tokens(model)
    if stable_tokens < minimum:
        return Plan(
            False, 0,
            f"prefix of ~{stable_tokens} tokens is below the {minimum}-token minimum; "
            "implicit caching will not fire either",
        )
    if reads_needed is not None and expected_reads < reads_needed:
        return Plan(
            False, 0,
            f"expected {expected_reads:.1f} reads but rent needs {reads_needed:.1f}; "
            "implicit caching is the cheaper bet",
        )
    ttl = max(60, int(reuse_window_hours * 3600))
    return Plan(
        True, ttl,
        f"~{stable_tokens} tokens reused {expected_reads:.1f} times justifies renting for {ttl}s",
    )


def rent(client: Any, model: Optional[str], system: Any, ttl_seconds: float) -> Optional[str]:
    """Create an explicit cache holding the system instruction; returns its name.

    This is a billable side effect: the cache accrues rent for its whole TTL.
    Callers gate it behind the break-even decision, never call it on a hunch.
    """
    cache = client.caches.create(
        model=model,
        config={"system_instruction": system, "ttl": f"{int(ttl_seconds)}s"},
    )
    return getattr(cache, "name", None)


def renew(client: Any, cache_name: str, ttl_seconds: float) -> None:
    """Push an existing cache's expiry out by one more TTL."""
    client.caches.update(name=cache_name, config={"ttl": f"{int(ttl_seconds)}s"})


def apply(kwargs: dict, cache_name: str) -> Applied:
    """Point a request at an already-created cache object.

    system_instruction is stripped: it lives inside the cache now, and the API
    rejects a request that carries both.
    """
    out = dict(kwargs)
    config = out.get("config")
    if config is None:
        out["config"] = {"cached_content": cache_name}
    elif isinstance(config, dict):
        config = {**config, "cached_content": cache_name}
        config.pop("system_instruction", None)
        out["config"] = config
    else:
        config = copy.copy(config)
        config.cached_content = cache_name
        if getattr(config, "system_instruction", None) is not None:
            config.system_instruction = None
        out["config"] = config
    return Applied(True, f"pointed at cache {cache_name}", out)
