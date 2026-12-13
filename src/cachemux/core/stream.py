"""Streamed responses.

A stream has no usage when the call returns. The numbers arrive inside the
events, and the last of them only at the very end. So the stream is handed back
inside a thin proxy that passes every event through untouched, reads usage off
the events as they go by, and records the call once the stream is finished.

The proxy never raises on its own account: a stream that cannot be measured is
recorded as unmeasured, and the caller's iteration is never disturbed.
"""
from typing import Any, Callable

from ..providers import Usage, dig, extract_stream_usage, extract_usage, merge_usage


class Meter:
    """Adds up the usage seen on a stream and reports it exactly once."""

    def __init__(self, provider: str, done: Callable[[Usage], None]) -> None:
        self.provider = provider
        self.usage = Usage()
        self._done = done
        self._finished = False

    def see(self, event: Any) -> None:
        try:
            self.usage = merge_usage(self.usage, extract_stream_usage(self.provider, event))
        except Exception:  # noqa: BLE001 - an odd event must not break the stream
            pass

    def finish(self, stream: Any = None) -> None:
        if self._finished:
            return
        self._finished = True
        if not self.usage.reported and stream is not None:
            # Helper streams (Anthropic's `messages.stream`) are usually read
            # through their own iterators, which bypass this proxy. They keep
            # the assembled message, and its usage, on the stream object.
            try:
                snapshot = dig(stream, ("current_message_snapshot",))
                if snapshot is not None:
                    self.usage = extract_usage(self.provider, snapshot)
            except Exception:  # noqa: BLE001
                pass
        try:
            self._done(self.usage)
        except Exception:  # noqa: BLE001
            pass


class StreamProxy:
    """Stands in for a provider stream: sync or async, iterator or context manager."""

    def __init__(self, target: Any, meter: Meter) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_meter", meter)
        object.__setattr__(self, "_entered", None)

    def _parts(self) -> tuple:
        return object.__getattribute__(self, "_target"), object.__getattribute__(self, "_meter")

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_target"), name)

    # ── sync ──────────────────────────────────────────────────────────────

    def __iter__(self):
        target, meter = self._parts()
        try:
            for event in target:
                meter.see(event)
                yield event
        finally:  # also runs when the caller breaks out early
            meter.finish(target)

    def __next__(self):
        target, meter = self._parts()
        try:
            event = next(target)
        except StopIteration:
            meter.finish(target)
            raise
        meter.see(event)
        return event

    def __enter__(self):
        target, meter = self._parts()
        entered = target.__enter__()
        object.__setattr__(self, "_entered", entered)
        # A stream returns itself; a stream *manager* returns the real stream.
        return self if entered is target else StreamProxy(entered, meter)

    def __exit__(self, *exc):
        target, meter = self._parts()
        try:
            return target.__exit__(*exc)
        finally:
            meter.finish(object.__getattribute__(self, "_entered") or target)

    # ── async ─────────────────────────────────────────────────────────────

    def __aiter__(self):
        return self._events()

    async def _events(self):
        target, meter = self._parts()
        try:
            async for event in target:
                meter.see(event)
                yield event
        finally:
            meter.finish(target)

    async def __anext__(self):
        target, meter = self._parts()
        try:
            event = await target.__anext__()
        except StopAsyncIteration:
            meter.finish(target)
            raise
        meter.see(event)
        return event

    async def __aenter__(self):
        target, meter = self._parts()
        entered = await target.__aenter__()
        object.__setattr__(self, "_entered", entered)
        return self if entered is target else StreamProxy(entered, meter)

    async def __aexit__(self, *exc):
        target, meter = self._parts()
        try:
            return await target.__aexit__(*exc)
        finally:
            meter.finish(object.__getattribute__(self, "_entered") or target)
