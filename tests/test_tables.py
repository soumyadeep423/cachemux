"""Per-model provider facts. These go stale, so the current models are pinned
here: a new model that needs a new row should fail a test, not fail silently."""
import pytest

from cachemux import break_even_reads, minimum_tokens, pricing_for
from cachemux.providers import anthropic


@pytest.mark.parametrize(
    ("model", "minimum"),
    [
        ("claude-fable-5-2", 512), ("claude-opus-5-5", 512), ("claude-opus-5", 512),
        ("claude-sonnet-5-5", 512), ("claude-haiku-5-5", 512),
        ("claude-opus-4-8", 1024), ("claude-sonnet-5", 1024), ("claude-sonnet-4-6", 1024),
        ("claude-opus-4-7", 2048),
        ("claude-opus-4-6", 4096), ("claude-haiku-4-5", 4096),
    ],
)
def test_anthropic_minimum_cacheable_prefix(model, minimum):
    assert minimum_tokens("anthropic", model) == minimum


def test_a_newer_model_does_not_inherit_the_older_models_row():
    # "sonnet-5" is a substring of "sonnet-5-5"; table order decides.
    assert minimum_tokens("anthropic", "claude-sonnet-5-5") == 512
    assert minimum_tokens("anthropic", "claude-sonnet-5") == 1024


@pytest.mark.parametrize(
    ("model", "multiplier"),
    [
        ("claude-fable-5-2", 0.025), ("claude-mythos-5-1", 0.025),
        ("claude-opus-5-5", 0.05), ("claude-sonnet-5-5", 0.05),
        ("claude-opus-5", 0.1), ("claude-haiku-5-5", 0.1), (None, 0.1),
    ],
)
def test_anthropic_cache_read_price_is_per_model(model, multiplier):
    assert anthropic.read_multiplier(model) == multiplier
    assert pricing_for("anthropic", 1.0, model).cache_read_multiplier == multiplier


def test_a_cheaper_read_lowers_the_break_even():
    old = break_even_reads(pricing_for("anthropic", 1.0, "claude-opus-5"))
    new = break_even_reads(pricing_for("anthropic", 1.0, "claude-fable-5-2"))
    assert round(old, 2) == 1.28
    assert round(new, 2) == 1.26
    assert new < old
