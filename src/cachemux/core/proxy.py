"""The transparent proxy that intercepts a provider's create() call.

Observation must never be the reason a request fails, so every bookkeeping step
runs after the response is in hand and is wrapped so it cannot raise into the
caller's code path.
"""
import asyncio
import inspect
import time
from collections.abc import Callable, Sequence
from typing import Any, Optional

from ..providers import CALL_PATHS, UNKNOWN, detect_provider, extract_usage
from .recorder import Call, Recorder
from .stream import Meter, StreamProxy


def on_event_loop() -> bool:
    """Whether this thread is running an event loop right now."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class Proxy:
    """Forwards every attribute to the wrapped object, swapping in an
    instrumented version of the one method we care about.

    This is Python's equivalent of a JavaScript Proxy: `__getattr__` runs only
    when normal attribute lookup fails, and since this object stores nothing
    under a public name, every dotted access lands here.
    """

    def __init__(
        self,
        target: Any,
        provider: str,
        recorder: Recorder,
        paths: Sequence[tuple],
        prefix: tuple = (),
        auto: bool = False,
        root: Any = None,
    ) -> None:
        # Bypass our own __setattr__, which would otherwise forward these to the
        # target and recurse forever.
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_provider", provider)
        object.__setattr__(self, "_recorder", recorder)
        object.__setattr__(self, "_paths", paths)
        object.__setattr__(self, "_prefix", prefix)
        object.__setattr__(self, "_auto", auto)
        # The raw client at the top of the chain, unwrapped so auto mode's own
        # SDK calls (Gemini caches.create) are never themselves intercepted.
        object.__setattr__(self, "_root", root if root is not None else target)

    def __getattr__(self, name: str) -> Any:
        target = object.__getattribute__(self, "_target")
        provider = object.__getattribute__(self, "_provider")
        recorder = object.__getattribute__(self, "_recorder")
        paths = object.__getattribute__(self, "_paths")
        prefix = object.__getattribute__(self, "_prefix")
        auto = object.__getattribute__(self, "_auto")
        root = object.__getattribute__(self, "_root")

        attr = getattr(target, name)
        here = prefix + (name,)

        if here in paths:
            return instrument(attr, provider, ".".join(here), recorder, auto, root)

        # Keep proxying while `here` is still a prefix of some intercepted path,
        # so client.chat.completions.create stays reachable without proxying the
        # entire SDK surface.
        if any(len(p) > len(here) and p[: len(here)] == here for p in paths):
            return Proxy(attr, provider, recorder, paths, here, auto, root)

        return attr

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_target"), name, value)

    def __dir__(self):
        return dir(object.__getattribute__(self, "_target"))

    # Dunder lookup happens on the type and never reaches __getattr__, so the
    # context-manager protocol is forwarded explicitly: SDK clients are used as
    # `with OpenAI() as client`, and the proxy must survive that.
    def __enter__(self):
        object.__getattribute__(self, "_target").__enter__()
        return self

    def __exit__(self, *exc):
        return object.__getattribute__(self, "_target").__exit__(*exc)

    async def __aenter__(self):
        await object.__getattribute__(self, "_target").__aenter__()
        return self

    async def __aexit__(self, *exc):
        return await object.__getattribute__(self, "_target").__aexit__(*exc)


def instrument(
    fn: Callable,
    provider: str,
    method: str,
    recorder: Recorder,
    auto: bool = False,
    root: Any = None,
) -> Callable:
    """Wrap a provider's create() so the call is timed and its usage recorded,
    and (in auto mode) so caching is set up when measurement says it pays."""

    # A path that can only stream (generate_content_stream, messages.stream).
    always_streams = method.rsplit(".", 1)[-1].endswith("stream")

    def prepare(kwargs: dict, blocking: bool = True) -> dict:
        if not auto:
            return kwargs
        try:
            return recorder.prepare(provider, kwargs, root, blocking=blocking)
        except Exception:  # noqa: BLE001 - a failed setup must not fail the call
            return kwargs

    def observe(kwargs: dict) -> None:
        try:
            recorder.observe(provider, kwargs.get("model"), kwargs)
        except Exception:  # noqa: BLE001 - observation must not break the caller
            pass

    def record(usage: Any, model: Optional[str], started: float, rewritten: bool) -> None:
        try:
            recorder.record(
                Call(
                    provider=provider,
                    method=method,
                    model=model,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    usage=usage,
                    auto=rewritten,
                )
            )
        except Exception:  # noqa: BLE001
            pass

    def deliver(response: Any, kwargs: dict, send: dict, model: Optional[str], started: float):
        """Hand the response back: recorded now, or metered if it is a stream."""
        rewritten = send is not kwargs
        if always_streams or kwargs.get("stream"):
            # Usage is only known when the stream ends, so the call is recorded
            # then, with the time the whole stream took.
            try:
                meter = Meter(provider, lambda usage: record(usage, model, started, rewritten))
                return StreamProxy(response, meter)
            except Exception:  # noqa: BLE001
                return response
        try:
            usage = extract_usage(provider, response)
        except Exception:  # noqa: BLE001
            return response
        record(usage, model, started, rewritten)
        return response

    def fail(exc: BaseException, model: Optional[str], started: float) -> None:
        try:
            recorder.record(
                Call(
                    provider=provider,
                    method=method,
                    model=model,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=type(exc).__name__,
                )
            )
        except Exception:  # noqa: BLE001
            pass

    if inspect.iscoroutinefunction(fn):

        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            model, started = kwargs.get("model"), time.perf_counter()
            # Never block the event loop on a setup call (see Recorder).
            send = prepare(kwargs, blocking=False)
            try:
                response = await fn(*args, **send)
            except BaseException as exc:
                fail(exc, model, started)
                raise
            # The ORIGINAL kwargs are profiled, on success only: a rejected
            # request never wrote a cache, and profiling the modified request
            # would make our own markers look like prompt drift.
            observe(kwargs)
            return deliver(response, kwargs, send, model, started)

        return async_wrapper

    async def settle(pending: Any, kwargs: dict, send: dict, model: Optional[str], started: float):
        try:
            response = await pending
        except BaseException as exc:
            fail(exc, model, started)
            raise
        observe(kwargs)
        return deliver(response, kwargs, send, model, started)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        model, started = kwargs.get("model"), time.perf_counter()
        send = prepare(kwargs, blocking=not on_event_loop())
        try:
            response = fn(*args, **send)
        except BaseException as exc:
            fail(exc, model, started)
            raise
        # The OpenAI and Anthropic async clients wrap `create` in a decorator,
        # so it is not a coroutine function: it is a plain function that hands
        # back a coroutine. The answer exists only once that has been awaited.
        if inspect.isawaitable(response):
            return settle(response, kwargs, send, model, started)
        observe(kwargs)
        return deliver(response, kwargs, send, model, started)

    return wrapper


def wrap(client: Any, recorder: Optional[Recorder] = None, auto: bool = True) -> Any:
    """Return an instrumented view of `client`.

    An unrecognised client is handed back untouched rather than proxied blindly,
    so an SDK cachemux has not been taught about behaves exactly as before.
    By default requests also get caching set up whenever the measured traffic
    says it pays; auto=False observes only.
    """
    provider = detect_provider(client)
    if provider == UNKNOWN:
        return client
    return Proxy(client, provider, recorder or Recorder(), CALL_PATHS[provider], auto=auto)
