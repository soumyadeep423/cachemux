"""cachemux against the real Gemini API.

    GEMINI_API_KEY=... python examples/live_gemini.py

Sends four small requests sharing a large stable prefix, so Gemini's implicit
caching has something to hit, then one with a poisoned prefix to show the
volatile-block report. Costs a few thousand input tokens total; well inside
the free tier.
"""
import os
import sys

from google import genai
from google.genai import types

from cachemux import Recorder, cachemux

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    sys.exit("Set GEMINI_API_KEY (a personal key from aistudio.google.com/apikey).")

MODEL = os.environ.get("CACHEMUX_DEMO_MODEL", "gemini-flash-latest")

# Big enough to clear the implicit-caching minimum (4,096 tokens on 3.x
# models); identical on every call.
SYSTEM = (
    "You are a meticulous assistant for a public-domain book club. "
    "Answer in one short sentence. House rules: cite no sources, never "
    "apologise, prefer concrete nouns, and keep every answer under 20 words. "
) * 150  # ~22k chars, ~5.5k tokens

AUTO = os.environ.get("CACHEMUX_DEMO_AUTO", "1") == "1"

recorder = Recorder()
client = cachemux(genai.Client(api_key=API_KEY), recorder, auto=AUTO)


def ask(question: str, system: str = SYSTEM) -> None:
    response = client.models.generate_content(
        model=MODEL,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=1000,
        ),
    )
    print(f"  Q: {question}\n  A: {(response.text or '').strip()[:80]}")


print(f"── four calls, identical system prompt ({MODEL})")
ask("Who wrote Dracula?")
ask("Who wrote Frankenstein?")
ask("Who wrote The Time Machine?")
ask("Who wrote Carmilla?")

print("\n── one call with a request counter in the system prompt (cache killer)")
ask("Who wrote Dracula?", system=f"{SYSTEM} [request 5]")

print()
print(recorder.report(base_input_per_mtok=0.30))

if AUTO:
    print("\n── what auto mode did")
    for applied in recorder.applied:
        print(f"  {applied.action}")
    for key, cache in recorder.rented.items():
        if cache["name"]:
            print(f"  rented {cache['name']} for prefix {key[2]}")
