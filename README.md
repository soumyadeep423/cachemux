<div align="center">

# cachemux

**Stop paying full price for the same prompt tokens.**
One wrapper makes LLM context caching measurable — and makes it pay — across OpenAI, Anthropic and Gemini.

[![PyPI](https://img.shields.io/pypi/v/cachemux.svg)](https://pypi.org/project/cachemux/)
[![Tests](https://img.shields.io/badge/tests-141%20passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)
[![Dependencies](https://img.shields.io/badge/dependencies-zero-lightgrey.svg)](pyproject.toml)

</div>

---

Providers sell cached input tokens at **90% off** — and make it your job to collect. Anthropic wants breakpoints placed, OpenAI wants routing pinned, Gemini rents you cache objects that bill by the hour whether or not anyone reads them. Get it wrong and caching **costs more than not caching**: a cache written and never read is a 25% surcharge on nothing.

cachemux is one line:

```bash
pip install cachemux
```

- ⚡ **Drop-in.** Wrap your existing SDK client; change nothing else.
- 💰 **Pays or it doesn't act.** Every caching decision clears a measured break-even (a 1.25× write needs 1.28 reads) before a single request is touched.
- 🔍 **Names the culprit.** Not "hit rate dropped" — *"the timestamp in `system` voids ~7,500 cacheable tokens per request."*
- 🛡️ **Never breaks a call.** cachemux failing means your request goes out exactly as written. There's a test for it.
- 📦 **Zero dependencies.** ~26 KB wheel, nothing dragged in.

```python
from anthropic import Anthropic
from cachemux import cachemux, Recorder

recorder = Recorder()
client = cachemux(Anthropic(), recorder)   # the only change to your code

# ... use the client exactly as before ...

print(recorder.report(base_input_per_mtok=5.0))
```

```text
cachemux report
  calls           : 12 (0 errored)
  hit rate        : 91.7%
  input tokens    : 480
  cache reads     : 23,100
  cache writes    : 2,100
  auto applied    : 9 requests
  cache spend     : 0.0247
  uncached cost   : 0.1260
  net saved       : 0.1013  (saving money)

prefix: anthropic / claude-opus-5
  requests analysed : 12
  stable prefix     : 2 blocks, ~2037 tokens
  volatile blocks   :
    [2] messages[0]: 12 variants, ~12 tokens uncacheable from here

  fix [2] messages[0] first: it alone costs ~12 tokens of cacheable prefix per request.
  verdict: worth it - a write costs 1.25x, so it needs 1.28 reads; 11.0 expected
```

The first call is always the cache *write*, so short sessions read low; the rate climbs toward 100% as reuse accumulates.

Try it with no API key: `python examples/demo.py`

## Why

Every major provider caches your prompt prefix, and every one does it differently:

| Provider | How it works | Who controls it | Cost of a cache write |
|---|---|---|---|
| **Anthropic** | Inline `cache_control` breakpoints, 4 max | You | 1.25x base input (5m), 2x (1h) |
| **OpenAI** | Automatic above 1,024 tokens | Nobody | 1.25x on GPT-5.6+, free before |
| **Gemini** | Automatic, or a rented cache object | You, optionally | Rent per token-hour |

Same headline discount, three different cost models. So **"should I cache this?" has a different answer per provider**, and caching can lose money outright:

- A cache written and never read costs *more* than not caching.
- A rented Gemini cache accrues rent whether or not anyone reads it.
- Anthropic silently skips caching below the model minimum, with no error.

A hit-rate dashboard shows none of that.

## What it does

- **Measures** — normalises every provider's cache token counts into one shape, so hit rate and real cost are comparable across providers.
- **Analyses** — splits each request into hashed blocks and names the exact block stopping your prefix from caching. A timestamp in your system prompt voids everything after it; cachemux points at it.
- **Decides** — computes the break-even (how many reads a cache needs to pay for its own write, or its rent) and compares it against your *measured* reuse.
- **Acts** — the default. Once the math clears, requests get caching set up on the way out: a `cache_control` breakpoint on Anthropic, a pinned `prompt_cache_key` on OpenAI, a rented explicit cache on Gemini. That cache is rented only for the reads implicit caching misses, at the real storage price for the model, and for ten minutes at a time: it renews while it is being read and lapses when it is not. `auto=False` to only observe.
- **Diagnoses** — when the hit rate drops, `diagnose()` compares two traffic windows and names the block that rotated the cache key.

## How it works

```text
your code ──▶ PREPARE (four gates) ──worth it──▶ ACT ──▶ SEND ──▶ provider API
                  ▲            │                          ▲           │
                  │            └──────── not yet ─────────┘           ▼
                  └─────── next request reads this ─────── OBSERVE + RECORD
```

Every request is fingerprinted; every caching decision is made from what was actually measured, never a guess. If cachemux fails at any step, the call still goes through uncached — **a caching layer must never take down an app**, and there's a test for it.

## The math, in one breath

An Anthropic cache write costs **1.25x** base input; a read costs **0.1x**:

```text
reads needed = (1.25 − 0.1) / (1 − 0.1) = 1.28 reads to break even
```

cachemux acts only when your measured reuse clears that bar. No dollar prices are bundled — the decision runs on multipliers, and you supply your own base rate for money reports. A shipped price list goes stale silently; yours doesn't.

## Design rules

1. **Zero config.** Import it and it works.
2. **If cachemux fails, the call still goes through uncached.**
3. **No new abstraction to learn.** Keep using your provider's SDK exactly as before.
4. **No runtime dependencies.**
5. **No bundled price list.**

## Layout

```text
src/cachemux/
├── providers/     one module per provider, same four functions each
│   ├── base.py        shared Usage / Applied types
│   ├── anthropic.py   breakpoints, usage fields, model minimums
│   ├── openai.py      prompt_cache_key routing
│   └── google.py      rent-or-not planning
├── analysis/      prefix.py (stability) + drift.py (what changed)
├── economics/     pricing.py (cost models, break-even)
└── core/          proxy.py (interception) + recorder.py (aggregation)
```

Adding a provider is one module in `providers/` and one line in its registry. Nothing above that layer branches on which provider it's holding.

## Status

**Working:** measurement, prefix analysis, break-even decisions, drift diagnosis, and automatic application (the default) on all three providers — live-verified against Gemini (rented explicit cache) and OpenAI (accepted `prompt_cache_key`).

**Streaming and async:** measured. A stream is recorded when it ends, with the usage its events carried. Covered: `stream=True` on all three providers, Anthropic's `messages.stream` helper, Gemini's `generate_content_stream`, and the async clients including `client.aio`.

**How it is tested:** 141 tests. The OpenAI and Gemini paths run the real SDKs against a mock transport, with no network and no key, including a full Gemini rent and renewal. The Anthropic paths are tested with fakes only.

**Know before you rely on it:**

- Each caching decision is made per request, against the last 256 requests for that model. No prompt text is kept in memory, only hashes and token counts.
- OpenAI sends usage on a stream only when you pass `stream_options={"include_usage": True}`. cachemux never adds that for you, because it changes what your code receives. Without it the call is recorded as unmeasured, not as a miss.
- Async callers never trigger a Gemini rent, because that is a blocking network call. They reuse a rental that a sync caller made.
- Minimum cacheable sizes and cache prices are facts about someone else's product. The tables here were checked in December 2026 and the current models are pinned by tests. Gemini storage is measured for 3 Flash and 2.5 Flash; any other model uses a cautious default, or the `storage_per_mtok_hour` you pass to `pricing_for()`.
- State is per process. Two replicas each measure and rent on their own.

## Development

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
pytest -q
ruff check src tests
```

## Licence

[MIT](LICENSE)
