"""Shared vocabulary every provider adapter speaks.

Each adapter module exposes the same four names, so the layers above never
branch on which provider they are holding:

    CALL_PATHS      attribute paths whose final callable is intercepted
    extract_usage   provider response -> Usage
    minimum_tokens  smallest prefix this model will actually cache
    apply           request kwargs -> request kwargs, with caching set up
"""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class Usage:
    """Token counts normalised across providers. None means 'not reported'."""

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cache_read_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None

    @property
    def cache_hit(self) -> bool:
        return bool(self.cache_read_tokens)

    @property
    def reported(self) -> bool:
        """Whether the provider returned any usage at all.

        A streaming handle or an SDK change can leave every field None; such a
        call is unmeasured, which is different from a cache miss.
        """
        return any(
            v is not None
            for v in (
                self.input_tokens,
                self.output_tokens,
                self.cache_read_tokens,
                self.cache_write_tokens,
            )
        )


def merge_usage(earlier: Usage, later: Usage) -> Usage:
    """Combine usage seen across the events of one stream.

    A stream reports usage in pieces (input counts first, the output count
    last), so for each field the latest reported value wins.
    """

    def pick(old: Optional[int], new: Optional[int]) -> Optional[int]:
        return new if new is not None else old

    return Usage(
        input_tokens=pick(earlier.input_tokens, later.input_tokens),
        output_tokens=pick(earlier.output_tokens, later.output_tokens),
        cache_read_tokens=pick(earlier.cache_read_tokens, later.cache_read_tokens),
        cache_write_tokens=pick(earlier.cache_write_tokens, later.cache_write_tokens),
    )


@dataclass(frozen=True)
class Applied:
    """What an adapter did to a request, so the decision can be inspected."""

    changed: bool
    action: str
    kwargs: dict


def dig(obj: Any, path: Sequence[str]) -> Any:
    """Follow an attribute path, tolerating dicts and missing links."""
    for name in path:
        if obj is None:
            return None
        obj = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    return obj


def first_int(obj: Any, *paths: Sequence[str]) -> Optional[int]:
    """First path that yields an int.

    Providers rename usage fields between SDK versions, so each value is looked
    up through several candidates rather than pinned to one spelling.
    """
    for path in paths:
        value = dig(obj, path)
        if isinstance(value, int):
            return value
    return None


def match_table(model: Optional[str], table: Sequence[tuple], default: Any) -> Any:
    """Look up a per-model value by substring match; the first match wins.

    Tables are therefore ordered most specific first: "sonnet-5-5" has to sit
    above "sonnet-5", or the newer model silently inherits the older value.
    """
    if not model:
        return default
    needle = model.lower().replace(".", "-")
    for fragment, value in table:
        if not fragment or fragment.replace(".", "-") in needle:
            return value
    return default


def match_minimum(model: Optional[str], table: Sequence[tuple], default: int) -> int:
    """Look up a model's minimum cacheable size by substring match."""
    return match_table(model, table, default)
