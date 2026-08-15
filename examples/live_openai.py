"""cachemux against the real OpenAI API.

    OPENAI_API_KEY=... python examples/live_openai.py
    CACHEMUX_DEMO_AUTO=1 to let auto mode pin prompt_cache_key.

OpenAI caches automatically above 1,024 prefix tokens; the caller's only lever
is prompt_cache_key routing, which is exactly what auto mode pins. Four calls
share a large stable system prompt, then one poisons it.
"""
import os
import sys

from openai import OpenAI

from cachemux import Recorder, cachemux

if not os.environ.get("OPENAI_API_KEY"):
    sys.exit("Set OPENAI_API_KEY.")

MODEL = os.environ.get("CACHEMUX_DEMO_MODEL", "gpt-5-mini")
AUTO = os.environ.get("CACHEMUX_DEMO_AUTO", "1") == "1"

# Comfortably above OpenAI's 1,024-token caching minimum; identical each call.
SYSTEM = (
    "You are a meticulous assistant for a public-domain book club. "
    "Answer in one short sentence. House rules: cite no sources, never "
    "apologise, prefer concrete nouns, and keep every answer under 20 words. "
) * 60  # ~9k chars, ~2.2k tokens

recorder = Recorder()
client = cachemux(OpenAI(), recorder, auto=AUTO)


def ask(question: str, system: str = SYSTEM) -> None:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
    )
    print(f"  Q: {question}\n  A: {(response.choices[0].message.content or '').strip()[:80]}")


print(f"── four calls, identical system prompt ({MODEL}, auto={AUTO})")
ask("Who wrote Dracula?")
ask("Who wrote Frankenstein?")
ask("Who wrote The Time Machine?")
ask("Who wrote Carmilla?")

print("\n── one call with a request counter in the system prompt (cache killer)")
ask("Who wrote Dracula?", system=f"{SYSTEM} [request 5]")

print()
print(recorder.report(base_input_per_mtok=0.25))

if AUTO:
    print("\n── what auto mode did")
    for applied in recorder.applied:
        print(f"  {applied.action}")
