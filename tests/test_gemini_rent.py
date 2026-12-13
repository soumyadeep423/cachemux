"""Renting a Gemini cache is the one caching move that can lose money, so the
rules for it are pinned here: real storage prices, no paying for what implicit
caching gives away, and a short rental that renews only while it is read."""
import time
import types

import pytest

from cachemux import Recorder, cachemux, pricing_for, should_cache


def ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


SYSTEM = "You are a meticulous assistant. Answer briefly. " * 450  # ~5.4k tokens
MODEL = "gemini-3-flash"


class FakeGoogle:
    def __init__(self, usage=None):
        self.sent, self.created, self.renewed = [], [], []
        self._usage = usage if usage is not None else ns()
        self.models = ns(generate_content=self._generate)
        self.caches = ns(create=self._create, update=self._update)

    def _generate(self, **kwargs):
        self.sent.append(kwargs)
        return ns(usage_metadata=self._usage)

    def _create(self, **kwargs):
        self.created.append(kwargs)
        return ns(name=f"cachedContents/{len(self.created)}")

    def _update(self, **kwargs):
        self.renewed.append(kwargs)


FakeGoogle.__module__ = "google.genai"


def turn(user):
    return {"model": MODEL, "config": {"system_instruction": SYSTEM}, "contents": user}


def rented_client(**recorder_options):
    fake = FakeGoogle()
    recorder = Recorder(**recorder_options)
    recorder._in_background = lambda work: work()  # run renewals inline
    client = cachemux(fake, recorder, auto=True)
    for user in ("a", "b", "c", "d"):
        client.models.generate_content(**turn(user))
    assert len(fake.created) == 1
    return fake, recorder, client


# ── the price of rent ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("model", "reads_per_hour"),
    [("gemini-3-flash", 2.22), ("gemini-2.5-flash", 3.70), ("some-future-model", 4.44)],
)
def test_break_even_reads_per_rented_hour(model, reads_per_hour):
    verdict = should_cache(
        pricing_for("google", 1.0, model), tokens=10_000, expected_reads=0, ttl_hours=1.0
    )
    assert verdict.reads_needed == pytest.approx(reads_per_hour, abs=0.01)


def test_a_prefix_read_less_often_than_break_even_is_not_rented():
    pricing = pricing_for("google", 1.0, "gemini-3-flash")
    assert not should_cache(pricing, tokens=10_000, expected_reads=1.5, ttl_hours=1.0).worth_it
    assert should_cache(pricing, tokens=10_000, expected_reads=3.0, ttl_hours=1.0).worth_it


def test_the_callers_own_storage_price_wins():
    pricing = pricing_for("google", 0.5, "gemini-3-flash", storage_per_mtok_hour=4.5)
    assert pricing.storage_per_mtok_hour == 4.5


# ── implicit caching is free; rent only buys what it misses ───────────────────


def test_reads_implicit_caching_already_serves_are_not_a_saving():
    pricing = pricing_for("google", 1.0, "gemini-3-flash")
    alone = should_cache(pricing, tokens=10_000, expected_reads=3, ttl_hours=1.0)
    mostly = should_cache(
        pricing, tokens=10_000, expected_reads=3, ttl_hours=1.0, implicit_hit_rate=0.8
    )
    always = should_cache(
        pricing, tokens=10_000, expected_reads=99, ttl_hours=1.0, implicit_hit_rate=1.0
    )
    assert alone.worth_it
    assert mostly.reads_needed == pytest.approx(alone.reads_needed * 5)
    assert not mostly.worth_it
    assert not always.worth_it and "implicit" in always.reason


def test_nothing_is_rented_while_implicit_caching_is_already_hitting():
    fake = FakeGoogle(usage=ns(prompt_token_count=5400, cached_content_token_count=5000))
    client = cachemux(fake, Recorder(), auto=True)

    for user in "abcdefgh":
        client.models.generate_content(**turn(user))

    assert fake.created == []
    assert all("cached_content" not in sent["config"] for sent in fake.sent)


# ── the sliding rental ────────────────────────────────────────────────────────


def test_the_rental_is_short():
    fake, recorder, _ = rented_client()
    assert fake.created[0]["config"]["ttl"] == "600s"


def test_a_read_in_the_back_half_of_the_window_renews_the_rental():
    fake, recorder, client = rented_client()
    (key,) = recorder.rented
    recorder.rented[key]["expires"] = time.time() + 100  # 500s of 600s gone

    client.models.generate_content(**turn("still busy"))

    assert fake.renewed == [{"name": "cachedContents/1", "config": {"ttl": "600s"}}]
    assert recorder.rented[key]["expires"] > time.time() + 500
    assert fake.sent[-1]["config"]["cached_content"] == "cachedContents/1"
    assert len(fake.created) == 1  # renewed, not rented again


def test_a_read_in_the_front_half_does_not_renew():
    fake, recorder, client = rented_client()
    client.models.generate_content(**turn("right after renting"))
    assert fake.renewed == []


def test_a_failed_renewal_never_breaks_the_call():
    fake, recorder, client = rented_client()
    (key,) = recorder.rented
    recorder.rented[key]["expires"] = time.time() + 100

    def refuse(**kwargs):
        raise RuntimeError("quota")

    fake.caches.update = refuse
    client.models.generate_content(**turn("still busy"))

    assert fake.sent[-1]["config"]["cached_content"] == "cachedContents/1"
    assert recorder._busy == set()  # and the next read may try again


def test_an_abandoned_rental_lapses_and_is_only_rented_again_on_new_reuse():
    fake, recorder, client = rented_client()
    (key,) = recorder.rented
    recorder.rented[key]["expires"] = time.time() - 1  # nobody read it; it ran out
    profile = recorder.profiles[("google", MODEL)]
    profile.times[:] = [t - 3600 for t in profile.times]  # that traffic is an hour old

    client.models.generate_content(**turn("one stray request"))

    assert len(fake.created) == 1
    assert "cached_content" not in fake.sent[-1]["config"]


def test_two_requests_at_once_rent_one_cache_not_two():
    fake = FakeGoogle()
    recorder = Recorder()
    client = cachemux(fake, recorder, auto=True)
    for user in ("a", "b"):
        client.models.generate_content(**turn(user))

    key = next(iter({("google", MODEL, b.digest) for s in recorder.profiles[("google", MODEL)]
                     .sequences for b in s[:1]}))
    recorder._busy.add(key)  # another thread is mid-rent for this prefix
    client.models.generate_content(**turn("c"))

    assert fake.created == []
    assert fake.sent[-1]["config"] == {"system_instruction": SYSTEM}
