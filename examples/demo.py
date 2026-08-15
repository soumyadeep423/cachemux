"""A runnable tour of what cachemux reports, using fake clients.

    python examples/demo.py

No API keys and no network. The fake client returns hand-written usage numbers
so the output is deterministic, which is the point: the report is what is being
demonstrated, not the provider.
"""
import types

from cachemux import Recorder, cachemux

# Long enough to clear Claude Opus 5's 512-token minimum, below which the
# request is sent uncached and none of this matters.
SYSTEM = "You are a meticulous assistant. Follow the house style guide. " * 80


def ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


def usage(read=0, write=0, inp=120, out=90):
    return ns(
        usage=ns(
            input_tokens=inp,
            output_tokens=out,
            cache_read_input_tokens=read,
            cache_creation_input_tokens=write,
        )
    )


class FakeAnthropic:
    def __init__(self, responses):
        queue = list(responses)
        self.messages = ns(create=lambda **kw: queue.pop(0))


FakeAnthropic.__module__ = "anthropic"


def scenario(title, responses, requests):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    recorder = Recorder()
    client = cachemux(FakeAnthropic(responses), recorder)
    for kwargs in requests:
        client.messages.create(**kwargs)
    print(recorder.report(base_input_per_mtok=5.0))


def turn(user, system=SYSTEM):
    return {
        "model": "claude-opus-5",
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }


if __name__ == "__main__":
    scenario(
        "1. Caching working as intended: one write, then reads",
        [usage(write=200_000), usage(read=200_000), usage(read=200_000)],
        [turn("first"), turn("second"), turn("third")],
    )

    scenario(
        "2. Written once, never read. A hit-rate dashboard would show 0% and "
        "leave you guessing why the bill went up.",
        [usage(write=200_000)],
        [turn("only ever asked once")],
    )

    scenario(
        "3. A counter in the system prompt. Every request writes a fresh cache "
        "because the prefix never repeats.",
        [usage(write=200_000) for _ in range(3)],
        [turn("same question", system=f"{SYSTEM} [request {i}]") for i in range(3)],
    )
