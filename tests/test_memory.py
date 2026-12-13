"""A long-running process must not grow, or slow down, with every request."""
import hashlib

from cachemux import PrefixProfile, Recorder, blocks_for
from cachemux.analysis import prefix as prefix_module
from cachemux.core import Call

SYSTEM = "You are a meticulous assistant. " * 200


def request(i):
    return {"model": "m", "system": SYSTEM, "messages": [{"role": "user", "content": f"q{i}"}]}


def test_history_keeps_no_prompt_text():
    profile = PrefixProfile()
    profile.add(blocks_for("anthropic", request(1)))

    stored = profile.sequences[0]
    assert all(block.text == "" for block in stored)
    # ...but still knows what was there and how big it was.
    assert stored[0].digest == hashlib.sha256(SYSTEM.encode()).hexdigest()[:16]
    assert stored[0].tokens == len(SYSTEM) // prefix_module.CHARS_PER_TOKEN


def test_history_is_a_bounded_window():
    profile = PrefixProfile(max_history=10)
    for i in range(50):
        profile.add(blocks_for("anthropic", request(i)))

    assert len(profile.sequences) == 10
    assert len(profile.times) == 10
    assert profile.stable_blocks == 1  # still measured, over the window


def test_a_block_is_hashed_once_not_on_every_comparison(monkeypatch):
    calls = []
    real = hashlib.sha256

    def counting(data):
        calls.append(1)
        return real(data)

    monkeypatch.setattr(prefix_module.hashlib, "sha256", counting)
    profile = PrefixProfile()
    for i in range(20):
        profile.add(blocks_for("anthropic", request(i)))
    hashed_while_building = len(calls)

    for _ in range(100):  # 100 decisions against that history
        assert profile.stable_blocks == 1
    assert len(calls) == hashed_while_building


def test_the_recorder_keeps_a_bounded_number_of_calls():
    recorder = Recorder(max_calls=5)
    for _ in range(20):
        recorder.record(Call(provider="anthropic", method="messages.create"))
    assert len(recorder.calls) == 5
