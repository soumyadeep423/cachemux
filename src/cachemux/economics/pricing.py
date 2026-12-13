"""Cost models and the break-even maths behind "is caching worth it here?".

Prices are expressed as MULTIPLIERS of a model's base input rate, not as dollar
amounts. Multipliers come from provider docs and change rarely; dollar rates
change often and vary by region, tier and contract. Callers supply their own
base rate, so cachemux never ships a price list that silently goes stale.

Documented multipliers (checked Dec 2026):
  Anthropic  read 0.1x (0.05x and 0.025x on the newest models, looked up per
             model), write 1.25x (5m TTL) or 2.0x (1h)
  OpenAI     read 0.1x, write 1.25x on GPT-5.6+, free on earlier models
  Gemini     read 0.1x, plus explicit caches rented per token-hour
"""
from dataclasses import dataclass
from typing import Optional

from ..providers import ANTHROPIC, GOOGLE, OPENAI
from ..providers import anthropic as anthropic_provider
from ..providers import google as google_provider


@dataclass(frozen=True)
class Pricing:
    """How a provider charges, relative to its base input rate.

    `base_input_per_mtok` is the only figure in real money.
    """

    base_input_per_mtok: float
    cache_read_multiplier: float = 0.1
    cache_write_multiplier: float = 1.25
    # Gemini only: explicit caches are rented, priced per million tokens per hour.
    storage_per_mtok_hour: float = 0.0

    def read_cost(self, tokens: int) -> float:
        return tokens / 1_000_000 * self.base_input_per_mtok * self.cache_read_multiplier

    def write_cost(self, tokens: int) -> float:
        return tokens / 1_000_000 * self.base_input_per_mtok * self.cache_write_multiplier

    def uncached_cost(self, tokens: int) -> float:
        return tokens / 1_000_000 * self.base_input_per_mtok

    def storage_cost(self, tokens: int, hours: float) -> float:
        return tokens / 1_000_000 * self.storage_per_mtok_hour * hours


# Multipliers only; base_input_per_mtok is supplied by the caller.
MULTIPLIERS = {
    ANTHROPIC: {"cache_read_multiplier": 0.1, "cache_write_multiplier": 1.25},
    OPENAI: {"cache_read_multiplier": 0.1, "cache_write_multiplier": 1.25},
    # Storage is priced per model, so pricing_for() fills it in.
    GOOGLE: {"cache_read_multiplier": 0.1, "cache_write_multiplier": 0.0},
}


def pricing_for(
    provider: str, base_input_per_mtok: float, model: Optional[str] = None, **overrides
) -> Pricing:
    """Provider defaults with the caller's real base rate applied.

    Pass `model` when it is known: some multipliers differ per model.
    """
    fields = {"cache_read_multiplier": 0.1, "cache_write_multiplier": 1.25}
    fields.update(MULTIPLIERS.get(provider, {}))
    if provider == ANTHROPIC:
        fields["cache_read_multiplier"] = anthropic_provider.read_multiplier(model)
    if provider == GOOGLE:
        ratio = google_provider.storage_ratio(model)
        fields["storage_per_mtok_hour"] = ratio * base_input_per_mtok
    fields.update(overrides)
    return Pricing(base_input_per_mtok=base_input_per_mtok, **fields)


@dataclass(frozen=True)
class Verdict:
    """Whether caching a prefix pays, and from which reuse onwards."""

    reads_needed: Optional[float]
    worth_it: bool
    reason: str

    def __repr__(self) -> str:
        return f"<Verdict worth_it={self.worth_it} reads_needed={self.reads_needed}: {self.reason}>"


def break_even_reads(pricing: Pricing) -> Optional[float]:
    """Minimum reads for a write-priced cache to beat paying full price.

    For N total calls:
        cached   = write_multiplier + read_multiplier * (N - 1)
        uncached = 1.0 * N

    Returns None when writes are free, since caching then pays from the first
    reuse and there is nothing to solve.
    """
    write, read = pricing.cache_write_multiplier, pricing.cache_read_multiplier
    if write <= 0:
        return None
    if read >= 1.0:
        return None  # a read costs as much as an uncached call; caching cannot win
    return (write - read) / (1.0 - read)


def should_cache(
    pricing: Pricing,
    tokens: int,
    expected_reads: float,
    minimum_tokens: int = 0,
    ttl_hours: float = 0.0,
    implicit_hit_rate: float = 0.0,
) -> Verdict:
    """Decide whether caching this prefix is worth it.

    `expected_reads` is how often the prefix is reused while the cache is alive,
    which the analysis layer measures from real traffic.

    `implicit_hit_rate` applies to rented caches: it is the share of reads the
    provider already serves from cache for free. Rent only buys the rest.
    """
    if minimum_tokens and tokens < minimum_tokens:
        return Verdict(
            None, False,
            f"{tokens} tokens is below the provider minimum of {minimum_tokens}, "
            "so the request would be sent uncached anyway",
        )

    # Rented caches (Gemini explicit): rent accrues whether or not anyone reads.
    if pricing.storage_per_mtok_hour > 0 and ttl_hours > 0:
        saving_per_read = pricing.uncached_cost(tokens) - pricing.read_cost(tokens)
        if saving_per_read <= 0:
            return Verdict(None, False, "cache reads cost as much as uncached input")
        # A read implicit caching would have served anyway is not a saving.
        saving_per_read *= 1.0 - min(1.0, max(0.0, implicit_hit_rate))
        if saving_per_read <= 0:
            return Verdict(None, False, "implicit caching already serves these reads for free")
        needed = pricing.storage_cost(tokens, ttl_hours) / saving_per_read
        return Verdict(
            needed, expected_reads >= needed,
            f"rent for {ttl_hours}h needs {needed:.1f} reads to pay for itself; "
            f"{expected_reads:.1f} expected",
        )

    needed = break_even_reads(pricing)
    if needed is None:
        return Verdict(1.0, expected_reads >= 1.0,
                       "writes are free, so caching pays from the first reuse")
    return Verdict(
        needed, expected_reads >= needed,
        f"a write costs {pricing.cache_write_multiplier}x, so it needs {needed:.2f} reads; "
        f"{expected_reads:.1f} expected",
    )
