"""Provider registry: detection, and a uniform handle on each adapter.

Adding a provider means adding one module beside this one and one line in
ADAPTERS. Nothing above this package branches on provider identity.
"""
from typing import Any, Optional

from . import anthropic, google, openai
from .base import Applied, Usage, dig, first_int, merge_usage

OPENAI = openai.NAME
ANTHROPIC = anthropic.NAME
GOOGLE = google.NAME
UNKNOWN = "unknown"

ADAPTERS = {
    OPENAI: openai,
    ANTHROPIC: anthropic,
    GOOGLE: google,
}

CALL_PATHS = {name: module.CALL_PATHS for name, module in ADAPTERS.items()}

__all__ = [
    "ADAPTERS", "CALL_PATHS", "Applied", "Usage",
    "OPENAI", "ANTHROPIC", "GOOGLE", "UNKNOWN",
    "adapter_for", "detect_provider", "extract_usage", "extract_stream_usage",
    "minimum_tokens", "dig", "first_int", "merge_usage",
]


def detect_provider(client: Any) -> str:
    """Identify the SDK from the client's own module path.

    Keyed on the module rather than the class name because every provider ships
    sync and async clients plus Azure and Vertex variants, and they all live
    under the same top-level module.
    """
    module = type(client).__module__.split(".")[0].lower()
    if module.startswith("openai"):
        return OPENAI
    if module.startswith("anthropic"):
        return ANTHROPIC
    if module.startswith("google") or module.startswith("genai"):
        return GOOGLE
    return UNKNOWN


def adapter_for(provider: str):
    return ADAPTERS.get(provider)


def extract_usage(provider: str, response: Any) -> Usage:
    adapter = adapter_for(provider)
    return adapter.extract_usage(response) if adapter else Usage()


def extract_stream_usage(provider: str, event: Any) -> Usage:
    """Usage carried by one stream event, wherever that provider puts it.

    Gemini and OpenAI Chat put it on the chunk itself, Anthropic's first event
    nests it under `message`, and OpenAI Responses nests it under `response`.
    """
    for candidate in (event, dig(event, ("message",)), dig(event, ("response",))):
        if candidate is None:
            continue
        usage = extract_usage(provider, candidate)
        if usage.reported:
            return usage
    return Usage()


def minimum_tokens(provider: str, model: Optional[str]) -> int:
    adapter = adapter_for(provider)
    return adapter.minimum_tokens(model) if adapter else 1024
