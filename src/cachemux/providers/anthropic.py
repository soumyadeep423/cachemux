"""Anthropic: explicit cache breakpoints.

The caller marks where the cacheable prefix ends with a `cache_control` block,
and everything before that marker is cached. Four markers per request maximum.

Docs (checked Dec 2026):
  usage.cache_read_input_tokens      tokens served from cache
  usage.cache_creation_input_tokens  tokens written to cache
  write costs 1.25x base input (5m TTL) or 2.0x (1h)
  reads cost 0.1x, but 0.05x on Opus 5.5 / Sonnet 5.5 and 0.025x on
    Fable and Mythos 5.1 / 5.2
  requests below the model minimum are sent uncached with no error raised

These tables are facts about someone else's product and they go stale: two of
the four newest models were wrong here within four months of release. Check
them against the provider's prompt caching page when a model ships.
"""
import copy
import json
from typing import Any, Optional

from .base import Applied, Usage, first_int, match_minimum, match_table

NAME = "anthropic"

# `create` covers stream=True; `stream` is the SDK's streaming helper.
CALL_PATHS = [("messages", "create"), ("messages", "stream")]

# Below these sizes the request is processed without caching and no error is
# returned, so an unchecked prefix quietly pays full price.
# Most specific first: the first matching fragment wins.
MINIMUMS = [
    ("sonnet-5-5", 512), ("haiku-5-5", 512),
    ("opus-5", 512), ("fable-5", 512), ("mythos-5", 512),
    ("opus-4-7", 2048), ("mythos-preview", 2048), ("haiku-3-5", 2048),
    ("opus-4-8", 1024), ("sonnet-5", 1024), ("sonnet-4-6", 1024), ("sonnet-4-5", 1024),
    ("opus-4-6", 4096), ("opus-4-5", 4096), ("haiku-4-5", 4096),
]

# What a cache read costs, as a share of the base input price.
READ_MULTIPLIERS = [
    ("fable-5-2", 0.025), ("mythos-5-2", 0.025), ("fable-5-1", 0.025), ("mythos-5-1", 0.025),
    ("opus-5-5", 0.05), ("sonnet-5-5", 0.05),
]

MAX_BREAKPOINTS = 4


def extract_usage(response: Any) -> Usage:
    return Usage(
        input_tokens=first_int(response, ("usage", "input_tokens")),
        output_tokens=first_int(response, ("usage", "output_tokens")),
        cache_read_tokens=first_int(response, ("usage", "cache_read_input_tokens")),
        cache_write_tokens=first_int(response, ("usage", "cache_creation_input_tokens")),
    )


def minimum_tokens(model: Optional[str]) -> int:
    return match_minimum(model, MINIMUMS, 1024)


def read_multiplier(model: Optional[str]) -> float:
    return match_table(model, READ_MULTIPLIERS, 0.1)


def _mark(node: Any, ttl: str) -> Any:
    """Attach cache_control to a content block, promoting plain text if needed."""
    control = {"type": "ephemeral"} if ttl == "5m" else {"type": "ephemeral", "ttl": ttl}
    if isinstance(node, str):
        return {"type": "text", "text": node, "cache_control": control}
    if isinstance(node, dict):
        return {**node, "cache_control": control}
    return node


def _already_marked(kwargs: dict) -> bool:
    """Whether the caller placed their own cache_control anywhere in the request."""
    return '"cache_control"' in json.dumps(kwargs, default=str)


def apply(kwargs: dict, blocks: list, stable: int, ttl: str = "5m") -> Applied:
    """Place one breakpoint at the end of the stable prefix.

    One marker, not four. Anthropic caches everything *before* a breakpoint, so
    a single marker at the boundary already covers the whole stable prefix.
    Spending the other three slots buys nothing unless the prompt has genuinely
    separate reuse frontiers.
    """
    if stable <= 0:
        return Applied(False, "nothing stable to cache", kwargs)
    if _already_marked(kwargs):
        return Applied(False, "caller already manages cache_control", kwargs)

    out = copy.deepcopy(kwargs)
    label = blocks[stable - 1].label

    if label.startswith("tool["):
        index = int(label[5:-1])
        tools = out.get("tools") or []
        if index < len(tools):
            tools[index] = _mark(tools[index], ttl)
            out["tools"] = tools
            return Applied(True, f"cache_control on tools[{index}]", out)

    if label.startswith("system"):
        system = out.get("system")
        if isinstance(system, str):
            out["system"] = [_mark(system, ttl)]
            return Applied(True, "cache_control on system", out)
        if isinstance(system, list) and system:
            index = int(label[7:-1]) if "[" in label else len(system) - 1
            system[index] = _mark(system[index], ttl)
            out["system"] = system
            return Applied(True, f"cache_control on system[{index}]", out)

    if label.startswith("messages["):
        index = int(label[9:-1])
        messages = out.get("messages") or []
        if index < len(messages):
            message = dict(messages[index])
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = [_mark(content, ttl)]
            elif isinstance(content, list) and content:
                content[-1] = _mark(content[-1], ttl)
                message["content"] = content
            messages[index] = message
            out["messages"] = messages
            return Applied(True, f"cache_control on messages[{index}]", out)

    return Applied(False, f"could not place a breakpoint at {label}", kwargs)
