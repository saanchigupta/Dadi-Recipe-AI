"""
Task 5.3 self-check: does the grounding step stop bad LLM answers?

No Ollama needed. We build a few test lines, pretend the LLM answered badly,
and check that our code drops or corrects each bad answer.

Run:  python -m app.events.check_grounding
"""

import sys

from app.audio.hinglish import add_roman_hinglish
from app.audio.quality import add_quality_checks
from app.events.from_llm import convert_llm_event, tokens_of
from app.lexicon.lexicon import load_lexicon
from app.lexicon.normalize import build_matchers, normalize_transcript


def make_transcript(lines):
    segments = []
    for i, text in enumerate(lines):
        words = text.split()
        segments.append({
            "id": f"seg_{i:04d}", "start": i * 5.0, "end": i * 5.0 + 4.0, "text": text,
            "avg_logprob": -0.3, "no_speech_prob": 0.01,
            "words": [{"word": w, "start": i * 5.0, "end": i * 5.0 + 4.0, "probability": 0.9} for w in words],
        })
    return normalize_transcript(add_quality_checks(add_roman_hinglish({"segments": segments})))


LINES = [
    "aaj ham sirf 10 minat men gaajar kaa halva banaaenge",          # 0 intro
    "aadha kilo gaajar dhokar chheel lenge",                          # 1 preparation
    "ghee men gaajar daalo aur tez aanch par 5 minat bhoono",         # 2 cooking
    "phir aadha leetar doodh daalo",                                  # 3
    "bache hue ghee men kaajoo baadaam bhoon lenge",                  # 4 remaining ghee
    "ek katori bar kaa cheeni daalo",                                 # 5
    "gais band karo",                                                 # 6
]

# (line, pretend LLM answer, what MUST happen)
CASES = [
    (2, {"type": "add_ingredient", "ingredient": "carrot", "quantity_phrase": "ek kilo", "evidence_words": "gaajar daalo"},
     "amount removed", lambda e, why: e and e["quantity"]["status"] == "not_stated"),
    (3, {"type": "add_ingredient", "ingredient": "carrot", "evidence_words": "daalo"},
     "dropped: carrot not spoken in this line", lambda e, why: e is None),
    (0, {"type": "timing", "duration_phrase": "10 minat", "evidence_words": "10 minat men"},
     "dropped: intro time claim", lambda e, why: e is None),
    (2, {"type": "add_ingredient", "ingredient": "ghee", "evidence_words": "ghee men"},
     "dropped: 'ghee men' is not an addition", lambda e, why: e is None),
    (4, {"type": "add_ingredient", "ingredient": "ghee", "evidence_words": "bache hue ghee"},
     "dropped: remaining ghee", lambda e, why: e is None),
    (1, {"type": "add_ingredient", "ingredient": "carrot", "quantity_phrase": "aadha kilo", "evidence_words": "aadha kilo gaajar"},
     "dropped: preparation line", lambda e, why: e is None),
    (5, {"type": "tip", "tip_english": "Use fresh carrots", "evidence_words": "taaze gaajar lo"},
     "dropped: evidence not in line", lambda e, why: e is None),
    (2, {"type": "heat", "heat_level": "high", "temperature_c": 180, "evidence_words": "tez aanch par"},
     "kept, invented 180 C removed", lambda e, why: e and "temperature_c" not in e["heat"]),
    (6, {"type": "action", "action": "turn_off", "evidence_words": "gais band karo"},
     "turned into heat: off", lambda e, why: e and e["type"] == "heat" and e["heat"]["level"] == "off"),
    (5, {"type": "add_ingredient", "ingredient": "sugar", "quantity_phrase": "ek katori", "evidence_words": "ek katori bar kaa cheeni daalo"},
     "kept with Task 4 quantity (150-200 ml)", lambda e, why: e and e["quantity"].get("from_lexicon") and e["quantity"]["min"] == 150),
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    lex = load_lexicon()
    matchers = build_matchers(lex["lookup"])
    segs = make_transcript(LINES)["segments"]
    passed = 0
    for line_no, answer, expected, check in CASES:
        seg = segs[line_no]
        event, why = convert_llm_event(answer, seg, lex, matchers, tokens_of(seg["text_roman"]), set())
        ok = bool(check(event, why))
        passed += ok
        result = f"dropped ({why})" if event is None else f"kept as {event['type']}"
        print(f"  {'PASS' if ok else 'FAIL'}  {expected:<42} -> {result}")
    print(f"\n{passed}/{len(CASES)} grounding checks passed.")
    sys.exit(0 if passed == len(CASES) else 1)


if __name__ == "__main__":
    main()
