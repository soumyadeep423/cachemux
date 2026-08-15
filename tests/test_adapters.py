"""Phase 4: each adapter honours one instruction its own way."""
from cachemux import blocks_for, minimum_tokens
from cachemux.providers import ANTHROPIC, GOOGLE, OPENAI
from cachemux.providers import anthropic as anthropic_adapter
from cachemux.providers import google as google_adapter
from cachemux.providers import openai as openai_adapter

SYSTEM = "You are a careful assistant. " * 40


def anthropic_request() -> dict:
    return {
        "model": "claude-opus-5",
        "system": SYSTEM,
        "messages": [{"role": "user", "content": "hello"}],
    }


# ── model minimums ────────────────────────────────────────────────────────────


def test_minimums_differ_by_model():
    assert minimum_tokens(ANTHROPIC, "claude-opus-5") == 512
    assert minimum_tokens(ANTHROPIC, "claude-sonnet-5") == 1024
    assert minimum_tokens(ANTHROPIC, "claude-haiku-4-5") == 4096
    assert minimum_tokens(GOOGLE, "gemini-3-flash") == 4096
    assert minimum_tokens(GOOGLE, "gemini-2.5-flash") == 2048
    assert minimum_tokens(OPENAI, "gpt-5") == 1024


def test_unknown_model_falls_back_to_a_safe_default():
    assert minimum_tokens(ANTHROPIC, None) == 1024
    assert minimum_tokens(ANTHROPIC, "some-future-model") == 1024


# ── Anthropic: place a breakpoint ─────────────────────────────────────────────


def test_breakpoint_lands_on_the_last_stable_block():
    kwargs = anthropic_request()
    blocks = blocks_for(ANTHROPIC, kwargs)

    result = anthropic_adapter.apply(kwargs, blocks, stable=1)  # system only

    assert result.changed
    assert result.kwargs["system"] == [
        {"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}
    ]


def test_a_one_hour_ttl_is_spelled_out():
    kwargs = anthropic_request()
    blocks = blocks_for(ANTHROPIC, kwargs)

    result = anthropic_adapter.apply(kwargs, blocks, stable=1, ttl="1h")

    assert result.kwargs["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_breakpoint_on_a_message_promotes_string_content():
    kwargs = anthropic_request()
    blocks = blocks_for(ANTHROPIC, kwargs)

    result = anthropic_adapter.apply(kwargs, blocks, stable=2)  # through messages[0]

    content = result.kwargs["messages"][0]["content"]
    assert content == [
        {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}
    ]


def test_the_callers_request_is_never_mutated():
    kwargs = anthropic_request()
    blocks = blocks_for(ANTHROPIC, kwargs)

    anthropic_adapter.apply(kwargs, blocks, stable=1)

    assert kwargs["system"] == SYSTEM  # still a plain string


def test_nothing_stable_means_nothing_to_do():
    kwargs = anthropic_request()
    result = anthropic_adapter.apply(kwargs, blocks_for(ANTHROPIC, kwargs), stable=0)
    assert result.changed is False
    assert result.kwargs is kwargs


# ── OpenAI: pin routing, change nothing else ──────────────────────────────────


def test_prompt_cache_key_is_derived_from_the_prefix():
    kwargs = {"messages": [{"role": "system", "content": SYSTEM}]}
    blocks = blocks_for(OPENAI, kwargs)

    result = openai_adapter.apply(kwargs, blocks, stable=1)

    assert result.changed
    assert len(result.kwargs["prompt_cache_key"]) == 32


def test_the_same_prefix_yields_the_same_key():
    a = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "x"}]}
    b = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "y"}]}

    key_a = openai_adapter.apply(a, blocks_for(OPENAI, a), 1).kwargs["prompt_cache_key"]
    key_b = openai_adapter.apply(b, blocks_for(OPENAI, b), 1).kwargs["prompt_cache_key"]

    assert key_a == key_b  # differing user turns must not scatter the routing


def test_a_caller_supplied_key_is_left_alone():
    kwargs = {"messages": [{"role": "system", "content": SYSTEM}], "prompt_cache_key": "mine"}
    result = openai_adapter.apply(kwargs, blocks_for(OPENAI, kwargs), stable=1)

    assert result.changed is False
    assert result.kwargs["prompt_cache_key"] == "mine"


def test_message_order_is_never_rewritten():
    """Reordering would help the cache and change the question. Not allowed."""
    kwargs = {
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "system", "content": SYSTEM},
        ]
    }
    result = openai_adapter.apply(kwargs, blocks_for(OPENAI, kwargs), stable=1)
    assert result.kwargs["messages"] == kwargs["messages"]


# ── Gemini: rent only when it earns its keep ──────────────────────────────────


def test_a_small_prefix_is_left_to_implicit_caching():
    plan = google_adapter.plan(
        stable_tokens=100, model="gemini-3-flash",
        expected_reads=100, reads_needed=1.0, reuse_window_hours=1.0,
    )
    assert plan.create is False
    assert "below the" in plan.reason


def test_too_few_reads_means_no_rented_cache():
    plan = google_adapter.plan(
        stable_tokens=10_000, model="gemini-3-flash",
        expected_reads=2, reads_needed=27.0, reuse_window_hours=1.0,
    )
    assert plan.create is False
    assert "implicit caching is the cheaper bet" in plan.reason


def test_ttl_follows_the_observed_reuse_window():
    plan = google_adapter.plan(
        stable_tokens=10_000, model="gemini-3-flash",
        expected_reads=50, reads_needed=1.1, reuse_window_hours=0.5,
    )
    assert plan.create is True
    assert plan.ttl_seconds == 1800  # not the 1-hour default


def test_ttl_never_goes_below_a_minute():
    plan = google_adapter.plan(
        stable_tokens=10_000, model="gemini-3-flash",
        expected_reads=50, reads_needed=1.1, reuse_window_hours=0.0001,
    )
    assert plan.ttl_seconds == 60


def test_pointing_a_request_at_a_cache():
    result = google_adapter.apply({"contents": ["hi"]}, "caches/abc123")
    assert result.kwargs["config"] == {"cached_content": "caches/abc123"}


def test_existing_config_is_preserved():
    result = google_adapter.apply({"config": {"temperature": 0.2}}, "caches/abc")
    assert result.kwargs["config"] == {"temperature": 0.2, "cached_content": "caches/abc"}
