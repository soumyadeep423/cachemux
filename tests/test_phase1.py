"""Phase 1: the wrapper observes without changing anything.

Fake clients stand in for the real SDKs. Each mirrors the response shape from
its provider's docs, and each declares the __module__ that detect_provider
keys off, so no provider package needs to be installed to run these.
"""
import types

import pytest

from cachemux import Recorder, cachemux, detect_provider
from cachemux.providers import ANTHROPIC, GOOGLE, OPENAI, UNKNOWN


def ns(**kwargs):
    """A stand-in for the SDK response objects, which expose attributes."""
    return types.SimpleNamespace(**kwargs)


# ── fake clients ──────────────────────────────────────────────────────────────


class FakeCompletions:
    def __init__(self, response, spy):
        self._response = response
        self._spy = spy

    def create(self, **kwargs):
        self._spy.append(kwargs)
        return self._response


class FakeOpenAI:
    def __init__(self, response, spy):
        self.chat = ns(completions=FakeCompletions(response, spy))
        self.api_key = "sk-test"


class FakeAnthropic:
    def __init__(self, response, spy):
        self.messages = FakeCompletions(response, spy)


class FakeGoogle:
    def __init__(self, response, spy):
        inner = FakeCompletions(response, spy)
        # Gemini's method is generate_content, not create.
        self.models = ns(generate_content=inner.create)


for cls, module in (
    (FakeOpenAI, "openai"),
    (FakeAnthropic, "anthropic"),
    (FakeGoogle, "google.genai"),
):
    cls.__module__ = module


# ── responses shaped like the real thing ──────────────────────────────────────

OPENAI_RESPONSE = ns(
    usage=ns(
        prompt_tokens=1500,
        completion_tokens=200,
        prompt_tokens_details=ns(cached_tokens=1024, cache_write_tokens=476),
    )
)

ANTHROPIC_RESPONSE = ns(
    usage=ns(
        input_tokens=120,
        output_tokens=340,
        cache_read_input_tokens=2048,
        cache_creation_input_tokens=0,
    )
)

GOOGLE_RESPONSE = ns(
    usage_metadata=ns(
        prompt_token_count=5000,
        candidates_token_count=180,
        cached_content_token_count=4096,
    )
)


# ── detection ─────────────────────────────────────────────────────────────────


def test_detects_each_provider():
    spy = []
    assert detect_provider(FakeOpenAI(OPENAI_RESPONSE, spy)) == OPENAI
    assert detect_provider(FakeAnthropic(ANTHROPIC_RESPONSE, spy)) == ANTHROPIC
    assert detect_provider(FakeGoogle(GOOGLE_RESPONSE, spy)) == GOOGLE
    assert detect_provider(object()) == UNKNOWN


def test_unknown_client_is_returned_untouched():
    client = object()
    assert cachemux(client) is client


# ── observation ───────────────────────────────────────────────────────────────


def test_openai_usage_is_normalised():
    spy, rec = [], Recorder()
    client = cachemux(FakeOpenAI(OPENAI_RESPONSE, spy), rec)

    assert client.chat.completions.create(model="gpt-5") is OPENAI_RESPONSE

    (call,) = rec.calls
    assert call.provider == OPENAI
    assert call.method == "chat.completions.create"
    assert call.model == "gpt-5"
    assert call.usage.input_tokens == 1500
    assert call.usage.output_tokens == 200
    assert call.usage.cache_read_tokens == 1024
    assert call.usage.cache_write_tokens == 476
    assert call.usage.cache_hit is True


def test_anthropic_usage_is_normalised():
    spy, rec = [], Recorder()
    client = cachemux(FakeAnthropic(ANTHROPIC_RESPONSE, spy), rec)

    client.messages.create(model="claude-opus-5")

    (call,) = rec.calls
    assert call.usage.cache_read_tokens == 2048
    assert call.usage.cache_write_tokens == 0
    assert call.usage.cache_hit is True


def test_google_usage_is_normalised():
    spy, rec = [], Recorder()
    client = cachemux(FakeGoogle(GOOGLE_RESPONSE, spy), rec)

    client.models.generate_content(model="gemini-3-flash")

    (call,) = rec.calls
    assert call.usage.input_tokens == 5000
    assert call.usage.cache_read_tokens == 4096
    # Gemini bills explicit cache storage by the hour, not per written token.
    assert call.usage.cache_write_tokens is None


def test_request_is_forwarded_unmodified():
    spy, rec = [], Recorder()
    client = cachemux(FakeOpenAI(OPENAI_RESPONSE, spy), rec)

    client.chat.completions.create(model="gpt-5", messages=[{"role": "user", "content": "hi"}])

    assert spy == [{"model": "gpt-5", "messages": [{"role": "user", "content": "hi"}]}]


def test_non_intercepted_attributes_pass_through():
    client = cachemux(FakeOpenAI(OPENAI_RESPONSE, []), Recorder())
    assert client.api_key == "sk-test"


# ── the never-break rule ──────────────────────────────────────────────────────


def test_provider_errors_propagate_and_are_recorded():
    class Boom:
        def create(self, **kwargs):
            raise RuntimeError("upstream down")

    class FakeBoom:
        def __init__(self):
            self.messages = Boom()

    FakeBoom.__module__ = "anthropic"

    rec = Recorder()
    client = cachemux(FakeBoom(), rec)

    with pytest.raises(RuntimeError, match="upstream down"):
        client.messages.create(model="claude-opus-5")

    (call,) = rec.calls
    assert call.error == "RuntimeError"
    assert rec.hit_rate is None  # errored calls are not scored
    # A rejected request never wrote a cache, so it must not count as reuse.
    assert rec.profiles == {}


def test_a_response_with_no_usage_is_unmeasured_not_a_miss():
    """A streaming handle carries no usage; scoring it as a miss would drag the
    hit rate down for traffic that was never measured at all."""
    rec = Recorder()
    client = cachemux(FakeOpenAI(ns(), []), rec)

    client.chat.completions.create(model="gpt-5")
    assert rec.hit_rate is None

    hit = cachemux(FakeOpenAI(OPENAI_RESPONSE, []), rec)
    hit.chat.completions.create(model="gpt-5")
    assert rec.hit_rate == 1.0  # the unmeasured call stays out of the ratio


def test_the_proxy_survives_a_with_block():
    class ClosingAnthropic:
        def __init__(self):
            self.messages = FakeCompletions(ANTHROPIC_RESPONSE, [])
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True
            return False

    ClosingAnthropic.__module__ = "anthropic"

    rec = Recorder()
    target = ClosingAnthropic()
    with cachemux(target, rec) as client:
        client.messages.create(model="claude-opus-5")

    assert target.closed  # the real client's cleanup ran
    assert rec.calls  # and the call inside the block was still instrumented


def test_broken_recorder_never_breaks_the_call():
    """The core promise: cachemux failing must not fail the caller's request."""

    class ExplodingRecorder(Recorder):
        def record(self, call):
            raise ValueError("recorder is broken")

    spy = []
    client = cachemux(FakeOpenAI(OPENAI_RESPONSE, spy), ExplodingRecorder())

    assert client.chat.completions.create(model="gpt-5") is OPENAI_RESPONSE


# ── aggregation ───────────────────────────────────────────────────────────────


def test_hit_rate():
    rec = Recorder()
    spy = []

    hit = cachemux(FakeOpenAI(OPENAI_RESPONSE, spy), rec)
    miss_response = ns(usage=ns(prompt_tokens=10, completion_tokens=5))
    miss = cachemux(FakeOpenAI(miss_response, spy), rec)

    hit.chat.completions.create(model="gpt-5")
    miss.chat.completions.create(model="gpt-5")

    assert rec.hit_rate == 0.5


def test_hit_rate_is_none_before_any_calls():
    assert Recorder().hit_rate is None


# ── async ─────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_async_clients_are_wrapped():
    class AsyncMessages:
        async def create(self, **kwargs):
            return ANTHROPIC_RESPONSE

    class FakeAsyncAnthropic:
        def __init__(self):
            self.messages = AsyncMessages()

    FakeAsyncAnthropic.__module__ = "anthropic"

    rec = Recorder()
    client = cachemux(FakeAsyncAnthropic(), rec)

    assert await client.messages.create(model="claude-opus-5") is ANTHROPIC_RESPONSE
    assert rec.calls[0].usage.cache_read_tokens == 2048
