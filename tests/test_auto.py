"""Auto mode: the middleware sets caching up once measurement says it pays.

Every test drives real traffic through the wrapper first, because auto mode
must never act on an unmeasured prompt.
"""
import types

from cachemux import Recorder, cachemux


def ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


ANTHROPIC_SYSTEM = "You are a meticulous assistant. Answer briefly. " * 80  # ~950 tokens
OPENAI_SYSTEM = "You are a meticulous assistant. Answer briefly. " * 120  # ~1.4k tokens
GOOGLE_SYSTEM = "You are a meticulous assistant. Answer briefly. " * 450  # ~5.4k tokens


class SpyCreate:
    """Records every kwargs actually sent to the provider."""

    def __init__(self, response=None):
        self.sent: list = []
        self._response = response if response is not None else ns(usage=ns())

    def __call__(self, **kwargs):
        self.sent.append(kwargs)
        return self._response


class FakeAnthropic:
    def __init__(self, spy):
        self.messages = ns(create=spy)


class FakeOpenAI:
    def __init__(self, spy):
        self.chat = ns(completions=ns(create=spy))


class FakeGoogle:
    def __init__(self, spy, caches_create=None):
        self.models = ns(generate_content=spy)
        self.caches = ns(create=caches_create or (lambda **kw: ns(name="cachedContents/abc")))


for cls, module in (
    (FakeAnthropic, "anthropic"),
    (FakeOpenAI, "openai"),
    (FakeGoogle, "google.genai"),
):
    cls.__module__ = module


def anthropic_turn(user):
    return {
        "model": "claude-opus-5",
        "system": ANTHROPIC_SYSTEM,
        "messages": [{"role": "user", "content": user}],
    }


def drive(client, method, turns):
    for t in turns:
        method(**t)


# ── anthropic ─────────────────────────────────────────────────────────────────


def test_anthropic_gets_a_breakpoint_once_reuse_clears_break_even():
    spy = SpyCreate()
    client = cachemux(FakeAnthropic(spy), Recorder(), auto=True)

    for user in ("a", "b", "c", "d"):
        client.messages.create(**anthropic_turn(user))

    # A write costs 1.25x and needs 1.28 reads. After three observed requests
    # the measured reuse is 2.0, so the fourth is the first to get a marker.
    for early in spy.sent[:3]:
        assert '"cache_control"' not in str(early.get("system"))
    (marked,) = spy.sent[3]["system"]
    assert marked["cache_control"] == {"type": "ephemeral"}
    assert marked["text"] == ANTHROPIC_SYSTEM


def test_auto_false_never_touches_a_request():
    spy = SpyCreate()
    client = cachemux(FakeAnthropic(spy), Recorder(), auto=False)

    for user in ("a", "b", "c", "d"):
        client.messages.create(**anthropic_turn(user))

    for sent in spy.sent:
        assert sent["system"] == ANTHROPIC_SYSTEM  # still the plain string


def test_a_callers_own_cache_control_is_respected():
    spy = SpyCreate()
    client = cachemux(FakeAnthropic(spy), Recorder(), auto=True)

    marked_system = [
        {"type": "text", "text": ANTHROPIC_SYSTEM, "cache_control": {"type": "ephemeral"}}
    ]
    for user in ("a", "b", "c", "d"):
        client.messages.create(model="claude-opus-5", system=marked_system,
                               messages=[{"role": "user", "content": user}])

    for sent in spy.sent:
        assert sent["system"] is marked_system  # never rewritten


def test_a_prefix_below_the_model_minimum_is_left_alone():
    spy = SpyCreate()
    client = cachemux(FakeAnthropic(spy), Recorder(), auto=True)

    for user in ("a", "b", "c", "d"):
        client.messages.create(model="claude-opus-5", system="tiny",
                               messages=[{"role": "user", "content": user}])

    for sent in spy.sent:
        assert sent["system"] == "tiny"


# ── openai ────────────────────────────────────────────────────────────────────


def test_openai_gets_prompt_cache_key_pinned():
    spy = SpyCreate()
    client = cachemux(FakeOpenAI(spy), Recorder(), auto=True)

    for user in ("a", "b", "c", "d"):
        client.chat.completions.create(
            model="gpt-5",
            messages=[{"role": "system", "content": OPENAI_SYSTEM},
                      {"role": "user", "content": user}],
        )

    assert "prompt_cache_key" not in spy.sent[0]
    key = spy.sent[3].get("prompt_cache_key")
    assert key  # pinned once reuse cleared break-even
    # and it is stable: the same prefix pins the same key
    client.chat.completions.create(
        model="gpt-5",
        messages=[{"role": "system", "content": OPENAI_SYSTEM},
                  {"role": "user", "content": "e"}],
    )
    assert spy.sent[4]["prompt_cache_key"] == key


# ── gemini: the rented cache ──────────────────────────────────────────────────


def google_turn(user):
    return {
        "model": "gemini-3-flash",
        "config": {"system_instruction": GOOGLE_SYSTEM},
        "contents": user,
    }


def test_gemini_rents_a_cache_and_rewrites_the_request():
    spy = SpyCreate(ns(usage_metadata=ns()))
    created = []

    def caches_create(**kwargs):
        created.append(kwargs)
        return ns(name="cachedContents/abc")

    client = cachemux(FakeGoogle(spy, caches_create), Recorder(), auto=True)
    for user in ("a", "b", "c", "d", "e"):
        client.models.generate_content(**google_turn(user))

    # Rented exactly once, holding the system instruction, with a bounded TTL.
    (rental,) = created
    assert rental["config"]["system_instruction"] == GOOGLE_SYSTEM
    assert rental["config"]["ttl"] == "600s"  # short, and renewed while it is read

    # Requests before break-even are untouched; after it they point at the
    # cache and no longer carry the system instruction.
    assert spy.sent[0]["config"] == {"system_instruction": GOOGLE_SYSTEM}
    for sent in spy.sent[3:]:
        assert sent["config"]["cached_content"] == "cachedContents/abc"
        assert "system_instruction" not in sent["config"]


def test_a_failed_rental_never_breaks_the_call_and_is_not_retried():
    attempts = []

    def exploding_create(**kwargs):
        attempts.append(kwargs)
        raise RuntimeError("no cache quota")

    spy = SpyCreate(ns(usage_metadata=ns()))
    rec = Recorder()
    client = cachemux(FakeGoogle(spy, exploding_create), rec, auto=True)

    for user in ("a", "b", "c", "d"):
        client.models.generate_content(**google_turn(user))

    assert len(spy.sent) == 4  # every call went through
    for sent in spy.sent:
        assert sent["config"] == {"system_instruction": GOOGLE_SYSTEM}  # unmodified
    assert len(attempts) == 1  # the refusal is remembered, not hammered
    (refusal,) = rec.applied
    assert not refusal.changed
    assert "rent refused" in refusal.action


def test_applied_actions_are_reported():
    spy = SpyCreate()
    rec = Recorder()
    client = cachemux(FakeAnthropic(spy), rec, auto=True)

    for user in ("a", "b", "c", "d"):
        client.messages.create(**anthropic_turn(user))

    assert len(rec.applied) == 1
    assert "auto applied    : 1 requests" in rec.report()
