# Changelog

## 0.2.0

Fixes found in a full review of 0.1.2. Each one was reproduced before it was fixed.

**Fixed**

- **Memory and speed.** The prefix profile kept the full text of every request and re-hashed all of it on each decision: 81 MB and 134 ms per decision after 2,000 requests. Blocks are now hashed once, no prompt text is kept, and history is a window of 256 requests: 0.7 ms per decision.
- **Several system prompts on one model.** Stability was measured across everything a model served, so an app with two personas had a stable prefix of zero and was never cached. The decision is now made per request, against the requests that resemble it.
- **Gemini rent could lose money.** Storage was priced at a break-even of 1.11 reads per hour for every model; real billing puts Gemini 3 Flash at 2.22 and 2.5 Flash at 3.70. The saving was also measured against no caching at all, ignoring the reads implicit caching serves for free. Both are corrected.
- **Async OpenAI and Anthropic calls were unmeasured.** Their `create` is a decorated plain function that returns a coroutine, so the call was recorded before it had an answer.
- **Stale provider tables.** Sonnet 5.5 and Haiku 5.5 cache from 512 tokens, not 1024. Cache reads cost 0.05x on Opus 5.5 and Sonnet 5.5 and 0.025x on Fable and Mythos 5.1 / 5.2.

**Added**

- Streaming is measured on all three providers, sync and async.
- Gemini `generate_content_stream` and the `client.aio` paths.
- Gemini rentals last ten minutes and renew in the background while they are read.
- Tests that run the real `openai` and `google-genai` SDKs against a mock transport.

**Changed**

- `Recorder` keeps the most recent 10,000 calls (`max_calls`). Totals cover that window.
- `pricing_for()` takes an optional `model`.
