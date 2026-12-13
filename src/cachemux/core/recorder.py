"""What was called, what it cost, and what shape the prompts were.

The recorder is deliberately the only place that turns tokens into money, and
it does so only when the caller supplies a rate. Reporting a dollar figure from
a bundled price list would be a number that goes stale without anyone noticing.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from ..analysis import PrefixProfile, blocks_for, estimate_reuse, family_reuse, shared_prefix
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
    # True when auto mode rewrote this request before it was sent.
    auto: bool = False

    def __repr__(self) -> str:  # keeps `print(recorder.calls)` readable
        u = self.usage
        cache = f" cached={u.cache_read_tokens}" if u.cache_read_tokens else ""
        return (
            f"<Call {self.provider}.{self.method} model={self.model} "
            f"{self.latency_ms:.0f}ms in={u.input_tokens} out={u.output_tokens}{cache}>"
        )


class Recorder:
    """Holds intercepted calls and the prefix shape of the requests behind them."""

    def __init__(
        self,
        max_calls: int = 10_000,
        gemini_ttl_seconds: float = google_provider.TTL_SECONDS,
    ) -> None:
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
        self.gemini_ttl_seconds = gemini_ttl_seconds
        # Guards `rented` and `_busy`. `_busy` holds prefixes with a rent or a
        # renewal in flight, so concurrent requests never pay for it twice.
        self._lock = threading.Lock()
        self._busy: set = set()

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

    def prepare(
        self, provider: str, kwargs: dict, client: object = None, blocking: bool = True
    ) -> dict:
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
            return self._prepare_google(kwargs, blocks, model, profile, client, blocking)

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
        model: Optional[str],
        profile: PrefixProfile,
        client: object,
        blocking: bool,
    ) -> dict:
        """Rent an explicit Gemini cache for the system prompt, or reuse ours.

        The rental is short (`gemini_ttl_seconds`) and renews itself while it is
        being read, so a busy prefix stays cached and an abandoned one stops
        costing rent within one window.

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
        ttl = self.gemini_ttl_seconds
        now = time.time()
        with self._lock:
            live = self.rented.get(key)
            if live is not None and live["expires"] <= now:
                live = None
            # Renew in the back half of the window only, and once at a time, so
            # a burst of reads sends one update and not one per read.
            renew = (
                live is not None
                and live["name"] is not None
                and blocking
                and live["expires"] - now < ttl / 2
                and key not in self._busy
            )
            if renew:
                self._busy.add(key)

        if live is not None:
            name = live["name"]
            if name is None:  # a denied rental, still cooling down
                return kwargs
            if renew:
                self._in_background(lambda: self._renew(client, key, name, ttl))
            applied = google_provider.apply(kwargs, name)
            self._note(applied)
            return applied.kwargs

        if not blocking:
            # Renting is a network call. On an event loop it would stall every
            # other task, so async callers only ever reuse a live rental.
            return kwargs

        # "The next window will look like the last one": the reads a rental
        # would get are the matching requests seen within one TTL.
        recent = sum(
            1
            for sequence, seen in zip(profile.sequences, profile.times)
            if now - seen <= ttl and shared_prefix(sequence, blocks) >= 1
        )
        decision = should_cache(
            pricing_for(GOOGLE, 1.0, model),
            tokens=blocks[0].tokens,
            expected_reads=float(recent),
            minimum_tokens=minimum_tokens(GOOGLE, model),
            ttl_hours=ttl / 3600,
            implicit_hit_rate=self.implicit_hit_rate(GOOGLE, model),
        )
        if not decision.worth_it:
            return kwargs

        with self._lock:
            if key in self._busy:
                return kwargs  # another thread is renting this prefix right now
            self._busy.add(key)
        try:
            name = google_provider.rent(client, model, system, ttl)
        except Exception as exc:  # noqa: BLE001
            # Rent denied (quota, permissions, tier). Remember the refusal for
            # one TTL so every subsequent call does not retry a doomed billable
            # request, and surface it instead of failing silently.
            with self._lock:
                self.rented[key] = {"name": None, "expires": now + ttl}
            self._note(Applied(False, f"rent refused: {exc}", kwargs))
            return kwargs
        finally:
            with self._lock:
                self._busy.discard(key)
        if not name:
            return kwargs
        with self._lock:
            started = time.time()
            # Drop rentals that have lapsed, so this map cannot grow forever.
            self.rented = {k: v for k, v in self.rented.items() if v["expires"] > started}
            self.rented[key] = {"name": name, "expires": started + ttl}
        applied = google_provider.apply(kwargs, name)
        self._note(applied)
        return applied.kwargs

    def _renew(self, client: object, key: tuple, name: str, ttl: float) -> None:
        try:
            google_provider.renew(client, name, ttl)
            with self._lock:
                live = self.rented.get(key)
                if live is not None and live["name"] == name:
                    live["expires"] = time.time() + ttl
        except Exception:  # noqa: BLE001
            # Letting a cache lapse is the correct fallback: a failed renewal
            # costs one later miss and never a request.
            pass
        finally:
            with self._lock:
                self._busy.discard(key)

    def _in_background(self, work) -> None:
        """Run `work` off the request path. A method so tests can run it inline."""
        threading.Thread(target=work, daemon=True).start()

    def implicit_hit_rate(self, provider: str, model: Optional[str], last: int = 50) -> float:
        """Share of recent untouched calls that were served from cache anyway.

        On Gemini that is implicit caching doing the job for free. Calls auto
        mode rewrote are left out: their hits were paid for, not free.
        """
        seen = [
            c
            for c in self.calls
            if c.provider == provider
            and c.model == model
            and c.error is None
            and not c.auto
            and c.usage.reported
        ][-last:]
        if not seen:
            return 0.0
        return sum(1 for c in seen if c.usage.cache_hit) / len(seen)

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
