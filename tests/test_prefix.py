"""Phase 3 and 6: finding the stable prefix, and naming what broke it."""
from cachemux import PrefixProfile, blocks_for, diagnose, estimate_reuse, explain
from cachemux.providers import ANTHROPIC, GOOGLE, OPENAI

SYSTEM = "You are a helpful assistant. " * 40  # ~1000 chars, ~250 tokens
TOOL = {"name": "search", "description": "search the web " * 20}


def anthropic_request(user: str, system: str = SYSTEM) -> dict:
    return {
        "model": "claude-opus-5",
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "tools": [TOOL],
    }


# ── splitting a request into blocks ───────────────────────────────────────────


def test_blocks_are_ordered_tools_system_messages():
    blocks = blocks_for(ANTHROPIC, anthropic_request("hello"))
    assert [b.label for b in blocks] == ["tool[0]", "system", "messages[0]"]


def test_each_tool_is_its_own_block():
    """One tool changing must not look like the whole tool array changing."""
    kwargs = {"tools": [TOOL, {"name": "clock"}], "messages": []}
    assert [b.label for b in blocks_for(ANTHROPIC, kwargs)] == ["tool[0]", "tool[1]"]


def test_openai_system_message_is_labelled_system():
    kwargs = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "hi"},
        ]
    }
    assert [b.label for b in blocks_for(OPENAI, kwargs)] == ["system", "messages[1]"]


def test_google_reads_system_instruction_off_config():
    class Config:
        system_instruction = SYSTEM

    kwargs = {"config": Config(), "contents": ["hello"]}
    assert [b.label for b in blocks_for(GOOGLE, kwargs)] == ["system", "contents[0]"]


def test_google_string_contents_is_one_block_not_one_per_character():
    """google-genai accepts contents as a bare string; found on live traffic
    being enumerated into per-character blocks."""
    kwargs = {"contents": "Who wrote Dracula?"}
    (block,) = blocks_for(GOOGLE, kwargs)
    assert block.label == "contents"
    assert block.text == "Who wrote Dracula?"


def test_google_reads_system_instruction_off_a_dict_config():
    """google-genai also accepts config as a plain dict; the system prompt must
    not silently vanish from the analysis in that form."""
    kwargs = {"config": {"system_instruction": SYSTEM}, "contents": ["hello"]}
    assert [b.label for b in blocks_for(GOOGLE, kwargs)] == ["system", "contents[0]"]


# ── stability ─────────────────────────────────────────────────────────────────


def test_stable_prefix_stops_at_the_first_difference():
    profile = PrefixProfile()
    for user in ("first", "second", "third"):
        profile.add(blocks_for(ANTHROPIC, anthropic_request(user)))

    # tool[0] and system are identical; messages[0] differs every time.
    assert profile.stable_blocks == 2
    assert profile.stable_tokens > 0


def test_a_volatile_block_early_voids_everything_after_it():
    profile = PrefixProfile()
    for i in range(3):
        # A timestamp in the system prompt: the classic cache killer.
        profile.add(blocks_for(ANTHROPIC, anthropic_request("same", system=f"{SYSTEM} {i}")))

    assert profile.stable_blocks == 1  # only the tool survives
    volatile = profile.volatile_blocks()
    assert volatile[0]["label"] == "system"
    assert volatile[0]["variants"] == 3
    assert volatile[0]["tokens_lost_after_here"] > 0


def test_single_request_is_all_stable():
    profile = PrefixProfile()
    profile.add(blocks_for(ANTHROPIC, anthropic_request("only one")))
    assert profile.stable_blocks == 3


def test_report_points_at_the_first_offender():
    profile = PrefixProfile()
    for i in range(2):
        profile.add(blocks_for(ANTHROPIC, anthropic_request("same", system=f"{SYSTEM}{i}")))

    text = profile.report()
    assert "fix [1] system first" in text


def test_report_says_so_when_the_prefix_is_clean():
    profile = PrefixProfile()
    for _ in range(3):
        profile.add(blocks_for(ANTHROPIC, anthropic_request("identical")))
    assert "fully stable" in profile.report()


def test_estimate_reuse_counts_repeats():
    profile = PrefixProfile()
    for user in ("a", "b", "c", "d"):
        profile.add(blocks_for(ANTHROPIC, anthropic_request(user)))
    assert estimate_reuse(profile) == 3.0


def test_estimate_reuse_ignores_repeats_that_outlive_the_cache():
    """Ten identical requests spread over a day never hit a five-minute cache."""
    profile = PrefixProfile()
    for user in ("a", "b", "c"):
        profile.add(blocks_for(ANTHROPIC, anthropic_request(user)))

    # First gap far exceeds the window; second gap sits inside it.
    profile.times[:] = [0.0, 10_000.0, 10_100.0]
    assert estimate_reuse(profile, window_seconds=300.0) == 1.0


def test_estimate_reuse_is_none_without_a_stable_prefix():
    profile = PrefixProfile()
    for i in range(3):
        profile.add(blocks_for(ANTHROPIC, {"tools": [{"n": i}], "messages": []}))
    assert estimate_reuse(profile) is None


# ── Phase 6: what changed ─────────────────────────────────────────────────────


def test_diagnose_names_the_block_that_rotated_the_key():
    before, after = PrefixProfile(), PrefixProfile()
    before.add(blocks_for(ANTHROPIC, anthropic_request("hi")))
    after.add(blocks_for(ANTHROPIC, anthropic_request("hi", system=SYSTEM + " v2")))

    (drift,) = diagnose(before, after)
    assert drift.position == 1
    assert drift.label == "system"
    assert drift.before != drift.after
    assert drift.tokens_lost_after_here > 0

    assert "block 1 (system)" in explain([drift])


def test_diagnose_is_quiet_when_nothing_changed():
    before, after = PrefixProfile(), PrefixProfile()
    before.add(blocks_for(ANTHROPIC, anthropic_request("hi")))
    after.add(blocks_for(ANTHROPIC, anthropic_request("hi")))

    assert diagnose(before, after) == []
    assert "No prefix change" in explain([])


def test_explain_flags_the_earliest_of_several_changes():
    before, after = PrefixProfile(), PrefixProfile()
    before.add(blocks_for(ANTHROPIC, anthropic_request("one")))
    after.add(blocks_for(ANTHROPIC, anthropic_request("two", system=SYSTEM + "!")))

    drifts = diagnose(before, after)
    assert len(drifts) == 2  # system and messages[0]
    text = explain(drifts)
    assert "block 1 (system)" in text
    assert "1 later block(s) also changed" in text
