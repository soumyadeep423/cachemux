"""What was called, what it cost, and what shape the prompts were.

The recorder is deliberately the only place that turns tokens into money, and
it does so only when the caller supplies a rate. Reporting a dollar figure from
a bundled price list would be a number that goes stale without anyone noticing.
"""
import time
from dataclasses import dataclass, field
from typing import Optional

from ..analysis import PrefixProfile, blocks_for, estimate_reuse, family_reuse
from ..economics import Pricing, pricing_for, should_cache
from ..providers import GOOGLE, UNKNOWN, Applied, Usage, adapter_for, dig, minimum_tokens
from ..providers import google as google_provider


@dataclass
class Call:
    """One intercepted request."""

    provider: str
    method: str
    model: Optional[str] = None
    latency_ms: float = 0.0
    usage: Usage = field(default_factory=Usage)
    error: Optional[str] = None

    def __repr__(self) -> str:  # keeps `print(recorder.calls)` readable
        u = self.usage
        cache = f" cached={u.cache_read_tokens}" if u.cache_read_tokens else ""
        return (
            f"<Call {self.provider}.{self.method} model={self.model} "
            f"{self.latency_ms:.0f}ms in={u.input_tokens} out={u.output_tokens}{cache}>"
        )


class Recorder:
    """Holds intercepted calls and the prefix shape of the requests behind them."""

    def __init__(self, max_calls: int = 10_000) -> None:
        # The most recent `max_calls` calls; older ones are dropped so memory
        # stays flat. Totals and the report cover this window.
        self.max_calls = max_calls
        self.calls: list[Call] = []
        # Keyed by (provider, model): prefix stability is only meaningful within
        # one model, since a different model is a different cache entirely.
        self.profiles: dict[tuple, PrefixProfile] = {}
        # What auto mode did to requests, newest last, for inspection. Kept
        # without the request body, and bounded; the counters hold the totals.
        self.applied: list = []
        self.applied_count = 0
        self.refused_count = 0
        # Explicit Gemini caches this recorder rented, keyed by
        # (provider, model, prefix digest) so a changed prompt never reuses a
        # stale cache. ponytail: in-process only; persist if multi-proc matters.
        self.rented: dict[tuple, dict] = {}

    def record(self, call: Call) -> None:
        self.calls.append(call)
        if len(self.calls) > self.max_calls:
            del self.calls[: len(self.calls) - self.max_calls]

    def _note(self, applied: Applied) -> None:
        """Remember what auto mode did, never the request it did it to."""
        if applied.changed:
            self.applied_count += 1
        else:
            self.refused_count += 1
        self.applied.append(Applied(applied.changed, applied.action, {}))
        if len(self.applied) > 1_000:
            del self.applied[:-1_000]

    def observe(self, provider: str, model: Optional[str], kwargs: dict) -> None:
        """Record the block structure of a successfully answered request."""
        profile = self.profiles.setdefault((provider, model), PrefixProfile())
        profile.add(blocks_for(provider, kwargs))

    def prepare(self, provider: str, kwargs: dict, client: object = None) -> dict:
        """Set up caching on an outgoing request, when measurement says it pays.

        Anthropic gets a cache_control breakpoint at the measured stable prefix,
        OpenAI gets prompt_cache_key pinned, and Gemini gets an explicit cache
        rented (via `client`) and pointed at, but only when renting beats the
        implicit caching Gemini already does for free.

        The break-even decision runs in multiplier space (a write costs 1.25x,
        needs 1.28 reads), so no dollar rate is required. Returns the kwargs
        untouched until at least two requests have been observed: acting on an
        unmeasured prompt is exactly the write-and-never-read failure this
        library exists to catch.
        """
        adapter = adapter_for(provider)
        if adapter is None:
            return kwargs

        model = kwargs.get("model")
        profile = self.profiles.get((provider, model))
        if profile is None or len(profile.sequences) < 2:
            return kwargs

        # Judged per request, not per model. Across everything one model
        # serves (several personas, several tenants) nothing may be stable,
        # while each request still repeats the prefix of its own family.
        blocks = blocks_for(provider, kwargs)
        candidates = family_reuse(profile, blocks)
        if not candidates:
            return kwargs

        if provider == GOOGLE:
            # Only the system instruction is rented: the shortest shared prefix.
            return self._prepare_google(kwargs, blocks, candidates[-1][1], model, profile, client)

        # Longest prefix first: cache as much as recent reuse can pay for.
        # base rate 1.0: worth_it depends only on the multipliers.
        for shared, reuse in candidates:
            decision = should_cache(
                pricing_for(provider, 1.0, model),
                tokens=sum(b.tokens for b in blocks[:shared]),
                expected_reads=reuse,
                minimum_tokens=minimum_tokens(provider, model),
            )
            if decision.worth_it:
                applied = adapter.apply(kwargs, blocks, shared)
                if applied.changed:
                    self._note(applied)
                return applied.kwargs
        return kwargs

    def _prepare_google(
        self,
        kwargs: dict,
        blocks: list,
        reuse: float,
        model: Optional[str],
        profile: PrefixProfile,
        client: object,
    ) -> dict:
        """Rent an explicit Gemini cache for the system prompt, or reuse ours.

        ponytail: only the system instruction is cached, not stable leading
        contents; extend the rented payload if measurement shows contents-heavy
        stable prefixes in the wild.
        """
        if client is None or not blocks or blocks[0].label != "system":
            return kwargs
        system = dig(kwargs.get("config"), ("system_instruction",))
        if not system:
            return kwargs

        key = (GOOGLE, model, blocks[0].digest)
        now = time.time()
        live = self.rented.get(key)
        if live and live["expires"] > now:
            if live["name"] is None:  # a denied rental, still cooling down
                return kwargs
            applied = google_provider.apply(kwargs, live["name"])
            self._note(applied)
            return applied.kwargs

        # TTL = the observed traffic window, clamped to [1 minute, 1 hour]:
        # rent accrues for the whole TTL whether or not anyone reads.
        ttl_seconds = max(60.0, min(3600.0, profile.times[-1] - profile.times[0]))
        decision = should_cache(
            pricing_for(GOOGLE, 1.0),
            tokens=blocks[0].tokens,
            expected_reads=reuse,
            minimum_tokens=minimum_tokens(GOOGLE, model),
            ttl_hours=ttl_seconds / 3600,
        )
        if not decision.worth_it:
            return kwargs

        try:
            name = google_provider.rent(client, model, system, ttl_seconds)
        except Exception as exc:  # noqa: BLE001
            # Rent denied (quota, permissions, tier). Remember the refusal for
            # one TTL so every subsequent call does not retry a doomed billable
            # request, and surface it instead of failing silently.
            self.rented[key] = {"name": None, "expires": now + ttl_seconds}
            self._note(Applied(False, f"rent refused: {exc}", kwargs))
            return kwargs
        if not name:
            return kwargs
        self.rented[key] = {"name": name, "expires": now + ttl_seconds}
        applied = google_provider.apply(kwargs, name)
        self._note(applied)
        return applied.kwargs

    @property
    def hit_rate(self) -> Optional[float]:
        """Share of measured calls that read something from cache.

        Errored calls and calls with no usage in the response (streaming
        handles, mainly) are unmeasured, not misses, so they are left out of
        both sides of the ratio. None until there is data.
        """
        scored = [c for c in self.calls if c.error is None and c.usage.reported]
        if not scored:
            return None
        return sum(1 for c in scored if c.usage.cache_hit) / len(scored)

    def totals(self) -> dict:
        """Raw token counts, independent of anyone's price list."""
        scored = [c for c in self.calls if c.error is None]
        return {
            "calls": len(scored),
            "errors": len(self.calls) - len(scored),
            "input_tokens": sum(c.usage.input_tokens or 0 for c in scored),
            "output_tokens": sum(c.usage.output_tokens or 0 for c in scored),
            "cache_read_tokens": sum(c.usage.cache_read_tokens or 0 for c in scored),
            "cache_write_tokens": sum(c.usage.cache_write_tokens or 0 for c in scored),
        }

    def savings(self, pricing: Pricing) -> dict:
        """What caching cost and what it saved, at the caller's own rates.

        Measured against the counterfactual of sending every cached token
        uncached, which is the only baseline that answers "was turning this on
        worth it".
        """
        t = self.totals()
        read, write = t["cache_read_tokens"], t["cache_write_tokens"]
        paid = pricing.read_cost(read) + pricing.write_cost(write)
        counterfactual = pricing.uncached_cost(read + write)
        return {
            "cache_spend": paid,
            "would_have_cost": counterfactual,
            "net_saved": counterfactual - paid,
        }

    def report(self, base_input_per_mtok: Optional[float] = None) -> str:
        """Human-readable summary. Money appears only if a rate is supplied."""
        t = self.totals()
        rate = "n/a" if self.hit_rate is None else f"{self.hit_rate:.1%}"
        lines = [
            "cachemux report",
            f"  calls           : {t['calls']} ({t['errors']} errored)",
            f"  hit rate        : {rate}",
            f"  input tokens    : {t['input_tokens']:,}",
            f"  cache reads     : {t['cache_read_tokens']:,}",
            f"  cache writes    : {t['cache_write_tokens']:,}",
        ]
        changed, refused = self.applied_count, self.refused_count
        if changed:
            lines.append(f"  auto applied    : {changed} requests")
        if refused:
            lines.append(f"  auto refused    : {refused} (see recorder.applied)")

        if base_input_per_mtok:
            providers = {c.provider for c in self.calls}
            provider = next(iter(providers)) if len(providers) == 1 else UNKNOWN
            s = self.savings(pricing_for(provider, base_input_per_mtok))
            verdict = "saving money" if s["net_saved"] > 0 else "COSTING money"
            lines += [
                f"  cache spend     : {s['cache_spend']:.4f}",
                f"  uncached cost   : {s['would_have_cost']:.4f}",
                f"  net saved       : {s['net_saved']:.4f}  ({verdict})",
            ]
            if len(providers) > 1:
                lines.append(
                    "  note            : mixed providers with one base rate; "
                    "generic multipliers applied"
                )

        for (provider, model), profile in self.profiles.items():
            lines.append(f"\nprefix: {provider} / {model}")
            # Indent the nested report without leaving whitespace-only lines.
            lines += [f"  {line}" if line else "" for line in profile.report().split("\n")]

            reuse = estimate_reuse(profile)
            if reuse is not None and base_input_per_mtok:
                decision = should_cache(
                    pricing_for(provider, base_input_per_mtok, model),
                    tokens=profile.stable_tokens,
                    expected_reads=reuse,
                    minimum_tokens=minimum_tokens(provider, model),
                )
                mark = "worth it" if decision.worth_it else "not worth it"
                lines.append(f"  verdict: {mark} - {decision.reason}")

        return "\n".join(lines)
