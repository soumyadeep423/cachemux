# cachemux

One wrapper for LLM context caching across providers. Measures whether it pays, and sets it up when it does.

```python
from anthropic import Anthropic
from cachemux import cachemux, Recorder

recorder = Recorder()
client = cachemux(Anthropic(), recorder)              # measures, then sets caching up
client = cachemux(Anthropic(), recorder, auto=False)  # observe only

# ... use the client exactly as before ...

print(recorder.report(base_input_per_mtok=5.0))
```

```
cachemux report
  calls           : 3 (0 errored)
  hit rate        : 66.7%
  cache reads     : 400,000
  cache writes    : 200,000
  net saved       : 1.5500  (saving money)

prefix: anthropic / claude-opus-5
  stable prefix     : 1 blocks, ~1240 tokens
  volatile blocks   :
    [1] messages[0]: 3 variants, ~9 tokens uncacheable from here
  verdict: worth it - a write costs 1.25x, so it needs 1.28 reads; 2.0 expected
```

Try it with no API key: `python examples/demo.py`

## Why

Every major provider caches your prompt prefix, and every one does it differently:

| Provider | How it works | Who controls it | Cost of a cache write |
|---|---|---|---|
| Anthropic | Inline `cache_control` breakpoints, 4 max | You | 1.25x base input (5m), 2x (1h) |
| OpenAI | Automatic above 1,024 tokens | Nobody | 1.25x on GPT-5.6+, free before |
| Gemini | Automatic, or a rented cache object | You, optionally | Rent per token-hour |

Same headline discount, three different cost models. So **"should I cache this?" has a different answer per provider**, and caching can lose money outright:

- A cache written and never read costs *more* than not caching.
- A rented Gemini cache accrues rent whether or not anyone reads it.
- Anthropic silently skips caching below the model minimum, with no error.

A hit-rate dashboard shows none of that.

## What it does

**Measures.** Reads the cache token counts each provider returns and normalises them, so hit rate and real cost are comparable across providers.

**Analyses.** Splits each request into blocks and hashes them, so it can tell you how far the stable prefix reaches and *which block* is stopping it going further. A timestamp in your system prompt voids everything after it, and this names it.

**Decides.** Works out the break-even: how many reads a cache needs before it pays for its own write, or its rent. Compares that against your observed reuse.

**Diagnoses.** When the hit rate drops, `diagnose()` compares two windows and names the block that rotated the cache key.

**Acts** (the default; `auto=False` to only observe). Once measured reuse clears the break-even, requests get caching set up on the way out: a `cache_control` breakpoint at the stable prefix on Anthropic, a pinned `prompt_cache_key` on OpenAI, and on Gemini a rented explicit cache, created only when renting beats the implicit caching Gemini already does for free. A caller's own caching setup is always respected, and nothing is ever applied to an unmeasured prompt.

## Design rules

1. **Zero config.** Import it and it works.
2. **If cachemux fails, the call still goes through uncached.** A caching layer must never take down an app. There's a test for this.
3. **No new abstraction to learn.** Keep using your provider's SDK exactly as before.
4. **No runtime dependencies.**
5. **No bundled price list.** You pass your own base rate; the multipliers come from provider docs. A shipped price list goes stale silently and reports confident wrong numbers.

## Layout

```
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

Working: measurement, prefix analysis, break-even decisions, drift diagnosis, and automatic application (the default) on all three providers, live-verified against Gemini (rented explicit cache) and OpenAI (accepted prompt_cache_key).

Verified against live Gemini traffic (`examples/live_gemini.py`, needs `GEMINI_API_KEY`). The first live run caught a real bug the fake-client tests could not: `contents` passed as a bare string was enumerated into one block per character. Fixed, with a regression test.

Not measured yet: streaming. A `create(stream=True)` call or `messages.stream(...)` returns before usage exists, so such calls are recorded but excluded from the hit rate rather than miscounted as misses.

## Development

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
pytest -q
ruff check src tests
```

## Licence

MIT
