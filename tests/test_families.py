"""One model, several system prompts: each request is judged against the
requests that resemble it, not against everything the model ever served."""
import types

from cachemux import PrefixProfile, Recorder, blocks_for, cachemux
from cachemux.analysis import family_reuse

PERSONA_A = "You are Jyoti, a careful astrologer. " * 120
PERSONA_B = "You are Armaan, a careful investment guide. " * 120


class FakeAnthropic:
    def __init__(self):
        self.sent = []
        self.messages = types.SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.sent.append(kwargs)
        return types.SimpleNamespace(usage=types.SimpleNamespace())


FakeAnthropic.__module__ = "anthropic"


def turn(system, user, history=()):
    return {
        "model": "claude-opus-5",
        "system": system,
        "messages": [*history, {"role": "user", "content": user}],
    }


def marked(sent):
    return isinstance(sent["system"], list) and "cache_control" in sent["system"][0]


def test_two_personas_on_one_model_both_get_cached():
    fake = FakeAnthropic()
    recorder = Recorder()
    client = cachemux(fake, recorder, auto=True)

    for i in range(6):  # A, B, A, B, ... interleaved
        for system in (PERSONA_A, PERSONA_B):
            client.messages.create(**turn(system, f"question {i}"))

    # Across all traffic nothing is stable: the system prompt alternates.
    assert recorder.profiles[("anthropic", "claude-opus-5")].stable_blocks == 0
    # Yet each persona's own prompt repeats, and each ends up cached.
    assert marked(fake.sent[-2]) and fake.sent[-2]["system"][0]["text"] == PERSONA_A
    assert marked(fake.sent[-1]) and fake.sent[-1]["system"][0]["text"] == PERSONA_B


def test_a_prompt_seen_only_once_is_left_alone():
    fake = FakeAnthropic()
    client = cachemux(fake, Recorder(), auto=True)

    for i in range(6):
        client.messages.create(**turn(PERSONA_A, f"question {i}"))
    client.messages.create(**turn(PERSONA_B, "first time anyone asked me"))

    assert not marked(fake.sent[-1])


def test_the_longest_prefix_that_reuse_can_pay_for_wins():
    profile = PrefixProfile()
    first = {"role": "user", "content": "long opening question " * 400}
    reply = {"role": "assistant", "content": "long first answer " * 400}
    # Three earlier requests share the system prompt AND the first exchange.
    for i in range(3):
        profile.add(blocks_for("anthropic", turn(PERSONA_A, f"follow-up {i}", (first, reply))))
    # Two more share only the system prompt.
    for i in range(2):
        profile.add(blocks_for("anthropic", turn(PERSONA_A, f"unrelated {i}")))

    outgoing = blocks_for("anthropic", turn(PERSONA_A, "another follow-up", (first, reply)))
    assert family_reuse(profile, outgoing) == [(3, 2.0), (1, 4.0)]


def test_reuse_only_counts_while_a_cache_would_be_warm():
    profile = PrefixProfile()
    for i in range(3):
        profile.add(blocks_for("anthropic", turn(PERSONA_A, f"q{i}")))
    profile.times[:] = [0.0, 10_000.0, 10_100.0]  # the first one is hours old

    outgoing = blocks_for("anthropic", turn(PERSONA_A, "now"))
    assert family_reuse(profile, outgoing, window_seconds=300.0) == [(1, 1.0)]
