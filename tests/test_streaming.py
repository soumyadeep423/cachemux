"""Streams. Usage arrives inside the events and is complete only at the end, so
the call is recorded when the stream finishes, and every event still reaches
the caller untouched."""
import asyncio
import types

from cachemux import Recorder, cachemux


def ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


def tag(cls, module):
    cls.__module__ = module
    return cls


class Stream:
    """A provider stream: iterable, and usable as a context manager."""

    def __init__(self, events):
        self._events = iter(events)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._events)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True


class AsyncStream:
    def __init__(self, events):
        self._events = iter(events)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._events)
        except StopIteration:
            raise StopAsyncIteration from None


ANTHROPIC_EVENTS = [
    ns(type="message_start", message=ns(usage=ns(
        input_tokens=12, output_tokens=1,
        cache_read_input_tokens=900, cache_creation_input_tokens=0))),
    ns(type="content_block_delta", delta=ns(text="Hel")),
    ns(type="content_block_delta", delta=ns(text="lo")),
    ns(type="message_delta", usage=ns(output_tokens=42)),
    ns(type="message_stop"),
]


def anthropic_client(events=ANTHROPIC_EVENTS):
    fake = tag(type("FakeAnthropic", (), {}), "anthropic")()
    fake.messages = ns(create=lambda **kw: Stream(events))
    return fake


# ── anthropic ─────────────────────────────────────────────────────────────────


def test_a_stream_is_recorded_when_it_ends_with_usage_from_its_events():
    recorder = Recorder()
    client = cachemux(anthropic_client(), recorder, auto=False)

    stream = client.messages.create(model="claude-opus-5", stream=True, messages=[])
    assert recorder.calls == []  # nothing is known yet

    seen = list(stream)

    assert seen == ANTHROPIC_EVENTS  # every event, untouched, in order
    (call,) = recorder.calls
    assert call.usage.input_tokens == 12
    assert call.usage.cache_read_tokens == 900
    assert call.usage.output_tokens == 42  # the final count, not the first
    assert recorder.hit_rate == 1.0


def test_a_stream_used_as_a_context_manager():
    recorder = Recorder()
    client = cachemux(anthropic_client(), recorder, auto=False)

    with client.messages.create(model="claude-opus-5", stream=True, messages=[]) as stream:
        text = "".join(e.delta.text for e in stream if e.type == "content_block_delta")

    assert text == "Hello"
    assert recorder.calls[0].usage.cache_read_tokens == 900


def test_breaking_out_early_still_records_the_call():
    recorder = Recorder()
    client = cachemux(anthropic_client(), recorder, auto=False)

    for event in client.messages.create(model="claude-opus-5", stream=True, messages=[]):
        if event.type == "content_block_delta":
            break

    (call,) = recorder.calls
    assert call.usage.cache_read_tokens == 900  # what had arrived by then


def test_the_sdk_streaming_helper_is_measured_from_its_final_message():
    """`with client.messages.stream(...) as s:` is read through `s.text_stream`,
    which never passes through the proxy. The helper keeps the final message."""

    class HelperStream:
        text_stream = ("Hel", "lo")
        current_message_snapshot = ns(usage=ns(
            input_tokens=12, output_tokens=42,
            cache_read_input_tokens=900, cache_creation_input_tokens=0))

    class Manager:
        def __enter__(self):
            return HelperStream()

        def __exit__(self, *exc):
            return None

    fake = tag(type("FakeAnthropic", (), {}), "anthropic")()
    fake.messages = ns(stream=lambda **kw: Manager())
    recorder = Recorder()
    client = cachemux(fake, recorder, auto=False)

    with client.messages.stream(model="claude-opus-5", messages=[]) as stream:
        assert "".join(stream.text_stream) == "Hello"

    (call,) = recorder.calls
    assert call.method == "messages.stream"
    assert call.usage.cache_read_tokens == 900
    assert call.usage.output_tokens == 42


def test_auto_mode_still_sets_caching_up_on_streamed_requests():
    system = "You are a meticulous assistant. Answer briefly. " * 80
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return Stream(ANTHROPIC_EVENTS)

    fake = tag(type("FakeAnthropic", (), {}), "anthropic")()
    fake.messages = ns(create=create)
    client = cachemux(fake, Recorder(), auto=True)

    for user in "abcd":
        list(client.messages.create(model="claude-opus-5", stream=True, system=system,
                                    messages=[{"role": "user", "content": user}]))

    assert sent[0]["system"] == system
    assert sent[3]["system"][0]["cache_control"] == {"type": "ephemeral"}


# ── openai ────────────────────────────────────────────────────────────────────


def openai_client(events):
    fake = tag(type("FakeOpenAI", (), {}), "openai")()
    fake.chat = ns(completions=ns(create=lambda **kw: Stream(events)))
    return fake


def test_openai_reports_usage_on_the_last_chunk():
    events = [
        ns(choices=[ns(delta=ns(content="Hi"))], usage=None),
        ns(choices=[], usage=ns(prompt_tokens=1500, completion_tokens=7,
                                prompt_tokens_details=ns(cached_tokens=1280))),
    ]
    recorder = Recorder()
    client = cachemux(openai_client(events), recorder, auto=False)

    list(client.chat.completions.create(model="gpt-5", stream=True, messages=[]))

    (call,) = recorder.calls
    assert call.usage.input_tokens == 1500
    assert call.usage.cache_read_tokens == 1280


def test_a_stream_without_usage_is_unmeasured_not_a_miss():
    """OpenAI only sends usage when asked (stream_options include_usage). The
    request is the caller's, so it is never changed to ask for it."""
    events = [ns(choices=[ns(delta=ns(content="Hi"))], usage=None)]
    recorder = Recorder()
    client = cachemux(openai_client(events), recorder, auto=False)

    list(client.chat.completions.create(model="gpt-5", stream=True, messages=[]))

    (call,) = recorder.calls
    assert not call.usage.reported
    assert recorder.hit_rate is None  # not counted as a miss


def test_an_event_that_cannot_be_read_never_breaks_the_stream():
    class Hostile:
        def __getattr__(self, name):
            raise RuntimeError("do not look at me")

    events = [Hostile(), ns(choices=[], usage=ns(prompt_tokens=10, completion_tokens=1))]
    recorder = Recorder()
    client = cachemux(openai_client(events), recorder, auto=False)

    assert len(list(client.chat.completions.create(model="gpt-5", stream=True, messages=[]))) == 2
    assert recorder.calls[0].usage.input_tokens == 10


# ── gemini: sync stream, and everything under client.aio ──────────────────────


GEMINI_CHUNKS = [
    ns(text="Hel", usage_metadata=None),
    ns(text="lo", usage_metadata=ns(prompt_token_count=5400, candidates_token_count=3,
                                    cached_content_token_count=5000)),
]


def google_client():
    async def generate(**kwargs):
        return ns(usage_metadata=ns(prompt_token_count=5400, candidates_token_count=3,
                                    cached_content_token_count=5000))

    async def generate_stream(**kwargs):
        return AsyncStream(GEMINI_CHUNKS)

    fake = tag(type("FakeGoogle", (), {}), "google.genai")()
    fake.models = ns(generate_content_stream=lambda **kw: Stream(GEMINI_CHUNKS))
    fake.aio = ns(models=ns(generate_content=generate, generate_content_stream=generate_stream))
    return fake


def test_gemini_sync_stream():
    recorder = Recorder()
    client = cachemux(google_client(), recorder, auto=False)

    text = "".join(c.text for c in client.models.generate_content_stream(model="gemini-3-flash"))

    assert text == "Hello"
    (call,) = recorder.calls
    assert call.method == "models.generate_content_stream"
    assert call.usage.cache_read_tokens == 5000


def test_gemini_async_call_is_measured():
    recorder = Recorder()
    client = cachemux(google_client(), recorder, auto=False)

    asyncio.run(client.aio.models.generate_content(model="gemini-3-flash", contents="hi"))

    (call,) = recorder.calls
    assert call.method == "aio.models.generate_content"
    assert call.usage.cache_read_tokens == 5000


def test_gemini_async_stream():
    recorder = Recorder()
    client = cachemux(google_client(), recorder, auto=False)

    async def run():
        stream = await client.aio.models.generate_content_stream(model="gemini-3-flash")
        return "".join([chunk.text async for chunk in stream])

    assert asyncio.run(run()) == "Hello"
    assert recorder.calls[0].usage.cache_read_tokens == 5000


def test_an_async_request_never_makes_a_blocking_rent_call():
    """Renting is a network call. On an event loop it would stall every other
    task, so async callers reuse a live rental but never create one."""
    system = "You are a meticulous assistant. Answer briefly. " * 450
    request = {"model": "gemini-3-flash", "config": {"system_instruction": system}}

    def client_with_rent_log():
        rented = []
        fake = tag(type("FakeGoogle", (), {}), "google.genai")()

        async def generate(**kwargs):
            return ns(usage_metadata=ns())  # no implicit hits: rent would pay

        fake.models = ns(generate_content=lambda **kw: ns(usage_metadata=ns()))
        fake.aio = ns(models=ns(generate_content=generate))
        fake.caches = ns(create=lambda **kw: rented.append(kw) or ns(name="cachedContents/1"))
        return cachemux(fake, Recorder(), auto=True), rented

    async def run(client):
        for user in "abcdef":
            await client.aio.models.generate_content(**request, contents=user)

    client, rented = client_with_rent_log()
    asyncio.run(run(client))
    assert rented == []

    # Control: the same traffic through the sync path does rent.
    client, rented = client_with_rent_log()
    for user in "abcdef":
        client.models.generate_content(**request, contents=user)
    assert len(rented) == 1


# ── a plain function that returns a coroutine ─────────────────────────────────


def test_a_decorated_async_create_is_recorded_after_it_is_awaited():
    """What the OpenAI and Anthropic async clients really expose: not an
    `async def`, but a decorated function handing back a coroutine."""

    async def real_create(**kwargs):
        return ns(usage=ns(input_tokens=12, output_tokens=3,
                           cache_read_input_tokens=900, cache_creation_input_tokens=0))

    def decorated(**kwargs):  # inspect.iscoroutinefunction(decorated) is False
        return real_create(**kwargs)

    fake = tag(type("FakeAsyncAnthropic", (), {}), "anthropic")()
    fake.messages = ns(create=decorated)
    recorder = Recorder()
    client = cachemux(fake, recorder, auto=False)

    async def run():
        pending = client.messages.create(model="claude-opus-5", messages=[])
        assert recorder.calls == []  # not recorded before there is an answer
        return await pending

    asyncio.run(run())
    (call,) = recorder.calls
    assert call.usage.cache_read_tokens == 900


def test_a_decorated_async_create_that_fails_is_recorded_as_an_error():
    async def real_create(**kwargs):
        raise TimeoutError("upstream")

    fake = tag(type("FakeAsyncAnthropic", (), {}), "anthropic")()
    fake.messages = ns(create=lambda **kw: real_create(**kw))
    recorder = Recorder()
    client = cachemux(fake, recorder, auto=False)

    async def run():
        await client.messages.create(model="claude-opus-5", messages=[])

    try:
        asyncio.run(run())
    except TimeoutError:
        pass
    else:
        raise AssertionError("the caller must still see the error")
    assert recorder.calls[0].error == "TimeoutError"
