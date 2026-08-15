"""Phase 2: turning observed tokens into a verdict about money."""
import types

import pytest

from cachemux import Recorder, cachemux, pricing_for
from cachemux.providers import ANTHROPIC

SYSTEM = "You are a careful assistant. " * 40


def ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


def response(read=0, write=0, inp=100, out=50):
    return ns(
        usage=ns(
            input_tokens=inp,
            output_tokens=out,
            cache_read_input_tokens=read,
            cache_creation_input_tokens=write,
        )
    )


class FakeAnthropic:
    """Replays a queue of responses, one per call."""

    def __init__(self, responses):
        queue = list(responses)
        self.messages = ns(create=lambda **kw: queue.pop(0))


FakeAnthropic.__module__ = "anthropic"


def request(user: str) -> dict:
    return {
        "model": "claude-opus-5",
        "system": SYSTEM,
        "messages": [{"role": "user", "content": user}],
    }


# ── totals ────────────────────────────────────────────────────────────────────


def test_totals_sum_across_calls():
    rec = Recorder()
    client = cachemux(FakeAnthropic([response(write=1000), response(read=1000)]), rec)

    client.messages.create(**request("one"))
    client.messages.create(**request("two"))

    t = rec.totals()
    assert t["calls"] == 2
    assert t["cache_write_tokens"] == 1000
    assert t["cache_read_tokens"] == 1000
    assert rec.hit_rate == 0.5


def test_errors_are_counted_but_not_scored():
    rec = Recorder()

    def boom(**kwargs):
        raise RuntimeError("down")

    class Broken:
        def __init__(self):
            self.messages = ns(create=boom)

    Broken.__module__ = "anthropic"
    client = cachemux(Broken(), rec)

    with pytest.raises(RuntimeError):
        client.messages.create(**request("x"))

    assert rec.totals() == {
        "calls": 0, "errors": 1, "input_tokens": 0,
        "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
    }


# ── money ─────────────────────────────────────────────────────────────────────


def test_savings_compare_against_paying_full_price():
    rec = Recorder()
    client = cachemux(FakeAnthropic([response(write=1_000_000), response(read=1_000_000)]), rec)
    client.messages.create(**request("one"))
    client.messages.create(**request("two"))

    s = rec.savings(pricing_for(ANTHROPIC, base_input_per_mtok=5.0))

    # write 1M at 1.25x (6.25) + read 1M at 0.1x (0.50) = 6.75 paid
    # 2M tokens uncached would have been 10.00
    assert s["cache_spend"] == pytest.approx(6.75)
    assert s["would_have_cost"] == pytest.approx(10.0)
    assert s["net_saved"] == pytest.approx(3.25)


def test_a_cache_written_and_never_read_loses_money():
    """The failure mode a hit-rate dashboard hides: writes with no reads."""
    rec = Recorder()
    client = cachemux(FakeAnthropic([response(write=1_000_000)]), rec)
    client.messages.create(**request("only once"))

    s = rec.savings(pricing_for(ANTHROPIC, base_input_per_mtok=5.0))
    assert s["net_saved"] < 0
    assert "COSTING money" in rec.report(base_input_per_mtok=5.0)


# ── the report ────────────────────────────────────────────────────────────────


def test_report_omits_money_when_no_rate_is_given():
    rec = Recorder()
    client = cachemux(FakeAnthropic([response(read=500)]), rec)
    client.messages.create(**request("hi"))

    text = rec.report()
    assert "hit rate" in text
    assert "net saved" not in text  # no invented prices


def test_report_includes_the_prefix_verdict():
    rec = Recorder()
    client = cachemux(FakeAnthropic([response(read=500), response(read=500)]), rec)
    client.messages.create(**request("one"))
    client.messages.create(**request("two"))

    text = rec.report(base_input_per_mtok=5.0)
    assert "prefix: anthropic / claude-opus-5" in text
    assert "stable prefix" in text
    assert "verdict:" in text


def test_report_flags_the_block_that_breaks_caching():
    rec = Recorder()
    client = cachemux(FakeAnthropic([response(), response()]), rec)

    # A counter in the system prompt: the prefix never repeats.
    for i in range(2):
        client.messages.create(model="claude-opus-5", system=f"{SYSTEM}{i}",
                               messages=[{"role": "user", "content": "same"}])

    text = rec.report()
    assert "fix [0] system first" in text


def test_mixed_providers_are_flagged_in_the_money_section():
    """One base rate cannot price two providers; the report must say so instead
    of silently applying generic multipliers."""
    rec = Recorder()

    client = cachemux(FakeAnthropic([response(read=500)]), rec)
    client.messages.create(**request("hi"))

    class FakeOpenAI:
        def __init__(self):
            self.chat = ns(completions=ns(create=lambda **kw: ns(
                usage=ns(prompt_tokens=100, completion_tokens=10)
            )))

    FakeOpenAI.__module__ = "openai"
    other = cachemux(FakeOpenAI(), rec)
    other.chat.completions.create(model="gpt-5")

    text = rec.report(base_input_per_mtok=5.0)
    assert "mixed providers" in text


def test_profiles_are_kept_per_model():
    rec = Recorder()
    client = cachemux(FakeAnthropic([response(), response()]), rec)

    client.messages.create(**{**request("a"), "model": "claude-opus-5"})
    client.messages.create(**{**request("b"), "model": "claude-sonnet-5"})

    assert set(rec.profiles) == {
        (ANTHROPIC, "claude-opus-5"),
        (ANTHROPIC, "claude-sonnet-5"),
    }
