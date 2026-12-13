"""The real openai SDK, driven through a mock transport: no network, no key.

Fakes only prove the wrapper against what the author believed the SDK does.
These run the SDK's own client, decorators and stream classes."""
import asyncio
import json

import pytest

openai = pytest.importorskip("openai")
httpx = pytest.importorskip("httpx")

from cachemux import Recorder, cachemux  # noqa: E402

USAGE = {"prompt_tokens": 1500, "completion_tokens": 2, "total_tokens": 1502,
         "prompt_tokens_details": {"cached_tokens": 1280}}
BASE = {"id": "c1", "created": 1, "model": "gpt-5"}


def sse(*chunks):
    lines = [f"data: {json.dumps({**BASE, 'object': 'chat.completion.chunk', **c})}\n\n"
             for c in chunks]
    return "".join(lines) + "data: [DONE]\n\n"


def handler(request):
    if json.loads(request.content).get("stream"):
        body = sse(
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]},
            {"choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": USAGE},
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)
    message = {"role": "assistant", "content": "Hello"}
    return httpx.Response(200, json={
        **BASE, "object": "chat.completion", "usage": USAGE,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    })


def sync_client(recorder):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return cachemux(openai.OpenAI(api_key="test", http_client=http), recorder, auto=False)


def async_client(recorder):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return cachemux(openai.AsyncOpenAI(api_key="test", http_client=http), recorder, auto=False)


MESSAGES = [{"role": "user", "content": "hi"}]


def test_sync_call():
    recorder = Recorder()
    reply = sync_client(recorder).chat.completions.create(model="gpt-5", messages=MESSAGES)
    assert reply.choices[0].message.content == "Hello"
    assert recorder.calls[0].usage.cache_read_tokens == 1280


def test_sync_stream():
    recorder = Recorder()
    stream = sync_client(recorder).chat.completions.create(
        model="gpt-5", messages=MESSAGES, stream=True)
    text = "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
    assert text == "Hello"
    assert recorder.calls[0].usage.cache_read_tokens == 1280


def test_sync_stream_as_a_context_manager():
    recorder = Recorder()
    client = sync_client(recorder)
    with client.chat.completions.create(model="gpt-5", messages=MESSAGES, stream=True) as stream:
        assert sum(1 for _ in stream) == 3
    assert recorder.calls[0].usage.cache_read_tokens == 1280


def test_async_call_is_measured():
    """Regression: the async `create` is a decorated plain function that
    returns a coroutine, so it used to be recorded before it had an answer."""
    recorder = Recorder()

    async def run():
        return await async_client(recorder).chat.completions.create(
            model="gpt-5", messages=MESSAGES)

    assert asyncio.run(run()).choices[0].message.content == "Hello"
    (call,) = recorder.calls
    assert call.usage.reported
    assert call.usage.cache_read_tokens == 1280


def test_async_stream():
    recorder = Recorder()

    async def run():
        stream = await async_client(recorder).chat.completions.create(
            model="gpt-5", messages=MESSAGES, stream=True)
        return "".join([c.choices[0].delta.content or "" async for c in stream if c.choices])

    assert asyncio.run(run()) == "Hello"
    assert recorder.calls[0].usage.cache_read_tokens == 1280


# ── google-genai ──────────────────────────────────────────────────────────────

genai = pytest.importorskip("google.genai")

GEMINI_USAGE = {"promptTokenCount": 5400, "candidatesTokenCount": 3,
                "totalTokenCount": 5403, "cachedContentTokenCount": 5000}
GEMINI_SYSTEM = "You are a meticulous assistant. Answer briefly. " * 450


def gemini_reply(text, usage=None):
    body = {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]}
    if usage:
        body["usageMetadata"] = usage
    return body


def gemini_client(recorder, auto=False, usage=GEMINI_USAGE, log=None):
    def handle(request):
        url, body = str(request.url), json.loads(request.content or b"{}")
        if log is not None:
            log.append((request.method, request.url.path, body))
        if "cachedContents" in url:
            return httpx.Response(200, json={"name": "cachedContents/abc"})
        if "streamGenerateContent" in url:
            chunks = (gemini_reply("Hel"), gemini_reply("lo", usage))
            sse_body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=sse_body)
        return httpx.Response(200, json=gemini_reply("Hello", usage))

    options = genai.types.HttpOptions(
        httpx_client=httpx.Client(transport=httpx.MockTransport(handle)),
        httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    return cachemux(genai.Client(api_key="test", http_options=options), recorder, auto=auto)


def test_gemini_all_four_paths_are_measured():
    recorder = Recorder()
    client = gemini_client(recorder)

    assert client.models.generate_content(model="gemini-3-flash", contents="hi").text == "Hello"
    stream = client.models.generate_content_stream(model="gemini-3-flash", contents="hi")
    assert "".join(chunk.text or "" for chunk in stream) == "Hello"

    async def run():
        reply = await client.aio.models.generate_content(model="gemini-3-flash", contents="hi")
        stream = await client.aio.models.generate_content_stream(
            model="gemini-3-flash", contents="hi")
        return reply.text, "".join([chunk.text or "" async for chunk in stream])

    assert asyncio.run(run()) == ("Hello", "Hello")
    assert [call.method for call in recorder.calls] == [
        "models.generate_content", "models.generate_content_stream",
        "aio.models.generate_content", "aio.models.generate_content_stream",
    ]
    assert all(call.usage.cache_read_tokens == 5000 for call in recorder.calls)


def test_gemini_rents_then_renews_a_cache_through_the_real_sdk():
    import time

    log = []
    recorder = Recorder()
    recorder._in_background = lambda work: work()
    no_implicit_hits = {"promptTokenCount": 5400, "candidatesTokenCount": 3,
                        "totalTokenCount": 5403}
    client = gemini_client(recorder, auto=True, usage=no_implicit_hits, log=log)
    request = {"model": "gemini-3-flash", "config": {"system_instruction": GEMINI_SYSTEM}}

    for user in "abcd":
        client.models.generate_content(**request, contents=user)

    (rent,) = [entry for entry in log if entry[0] == "POST" and "cachedContents" in entry[1]]
    assert rent[2]["ttl"] == "600s"
    last = log[-1][2]
    assert last["cachedContent"] == "cachedContents/abc"
    assert "systemInstruction" not in last  # it lives in the cache now

    (key,) = recorder.rented
    recorder.rented[key]["expires"] = time.time() + 100  # deep in the back half
    client.models.generate_content(**request, contents="e")

    (renewal,) = [entry for entry in log if entry[0] == "PATCH"]
    assert renewal[1].endswith("cachedContents/abc")
    assert renewal[2]["ttl"] == "600s"
