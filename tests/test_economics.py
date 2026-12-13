"""Phase 5: the break-even maths that decides whether caching pays."""
import pytest

from cachemux import Pricing, break_even_reads, pricing_for, should_cache
from cachemux.providers import ANTHROPIC, GOOGLE, OPENAI


def test_read_is_ten_times_cheaper_than_uncached():
    p = pricing_for(ANTHROPIC, base_input_per_mtok=5.0)
    assert p.uncached_cost(1_000_000) == 5.0
    assert p.read_cost(1_000_000) == pytest.approx(0.5)
    assert p.write_cost(1_000_000) == pytest.approx(6.25)


def test_break_even_for_a_surcharged_write():
    """write 1.25x, read 0.1x -> (1.25 - 0.1) / (1 - 0.1) = 1.28 reads."""
    p = pricing_for(ANTHROPIC, base_input_per_mtok=5.0)
    assert break_even_reads(p) == pytest.approx(1.2778, rel=1e-3)


def test_free_writes_pay_from_the_first_reuse():
    p = Pricing(base_input_per_mtok=5.0, cache_write_multiplier=0.0)
    assert break_even_reads(p) is None

    verdict = should_cache(p, tokens=10_000, expected_reads=1)
    assert verdict.worth_it
    assert "first reuse" in verdict.reason


def test_caching_cannot_win_when_a_read_costs_full_price():
    p = Pricing(base_input_per_mtok=5.0, cache_read_multiplier=1.0)
    assert break_even_reads(p) is None


@pytest.mark.parametrize(
    ("reads", "expected"),
    [(0, False), (1, False), (2, True), (50, True)],
)
def test_should_cache_tracks_the_break_even_point(reads, expected):
    p = pricing_for(OPENAI, base_input_per_mtok=2.5)
    assert should_cache(p, tokens=10_000, expected_reads=reads).worth_it is expected


def test_below_the_provider_minimum_nothing_is_cached():
    p = pricing_for(ANTHROPIC, base_input_per_mtok=5.0)
    verdict = should_cache(p, tokens=100, expected_reads=1000, minimum_tokens=1024)
    assert verdict.worth_it is False
    assert "below the provider minimum" in verdict.reason


# ── Gemini: rent is charged whether or not anyone reads ───────────────────────


def test_rented_cache_needs_enough_reads_to_cover_the_rent():
    """Gemini 3 Flash: an hour of storage costs 2.0x the input price, against a
    0.9x saving per read -> 2.22 reads per rented hour."""
    p = pricing_for(GOOGLE, base_input_per_mtok=1.0, model="gemini-3-flash")
    verdict = should_cache(p, tokens=100_000, expected_reads=5, ttl_hours=1.0)
    assert verdict.reads_needed == pytest.approx(2.222, rel=1e-2)
    assert verdict.worth_it


def test_a_long_ttl_can_make_a_rented_cache_lose_money():
    p = pricing_for(GOOGLE, base_input_per_mtok=1.0, model="gemini-3-flash")
    verdict = should_cache(p, tokens=100_000, expected_reads=5, ttl_hours=24.0)
    assert verdict.reads_needed == pytest.approx(53.33, rel=1e-2)
    assert verdict.worth_it is False
    assert "rent" in verdict.reason


def test_gemini_is_the_only_provider_that_charges_rent():
    assert pricing_for(GOOGLE, 1.0).storage_per_mtok_hour > 0
    assert pricing_for(ANTHROPIC, 1.0).storage_per_mtok_hour == 0
    assert pricing_for(OPENAI, 1.0).storage_per_mtok_hour == 0


def test_overrides_win_over_provider_defaults():
    p = pricing_for(ANTHROPIC, base_input_per_mtok=5.0, cache_write_multiplier=2.0)
    assert p.cache_write_multiplier == 2.0  # the 1h TTL rate
    assert break_even_reads(p) == pytest.approx(2.111, rel=1e-3)
