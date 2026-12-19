"""
Task 9.1: Plain Python helpers that the agents' tools call.

There is NO AI in this file. Every function only reads the files that
Tasks 1-8 already wrote (transcript.json, events.json, recipe.json) and
returns short text. Keeping this separate means:
  * we can test the tools without Ollama, and
  * Developer B's UI can call the same functions directly.

Every line we return starts with its timestamp, e.g. "[00:19.0-00:25.0]",
so the agent can cite where in the video Dadi said it.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from app.audio.transcribe import format_time
from app.lexicon.lexicon import load_lexicon
from app.lexicon.normalize import spelling_key

OUTPUT_ROOT = Path("output")

# Spices and salt do NOT scale like milk or carrots: double the halwa does
# not need double the cardamom. These categories are flagged "adjust to taste".
TASTE_CATEGORIES = {"spice", "herb"}
TASTE_NAMES = {"salt", "sugar", "jaggery"}   # sweetness/salt: also by taste


# ---------------------------------------------------------------- loading
@lru_cache(maxsize=8)
def _read(video_id: str, name: str) -> dict:
    path = OUTPUT_ROOT / video_id / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier tasks for '{video_id}' first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_transcript(video_id: str) -> dict:
    return _read(video_id, "transcript.json")


def load_events(video_id: str) -> dict:
    return _read(video_id, "events.json")


def load_recipe(video_id: str) -> dict:
    return _read(video_id, "recipe.json")


def span(start: float, end: float) -> str:
    return f"[{format_time(start)}-{format_time(end)}]"


# ---------------------------------------------------------------- search
def _expand_term(term: str) -> set[str]:
    """
    "milk" -> {"milk", "doodh", "dudh", ...}: an English name finds Dadi's
    Hindi words too, and a Hindi word finds its other spellings.
    Returns spelling keys (see Task 4.2) so "gaajar" and "gajar" both match.
    """
    term = term.lower().strip()
    keys = {spelling_key(w) for w in term.split()}
    cooking = load_lexicon()["cooking"]
    for section in ("ingredients", "actions"):
        for name, entry in cooking.get(section, {}).items():
            variants = [name] + entry.get("variants", []) + entry.get("uncertain_variants", [])
            if term in (v.lower() for v in variants):
                for v in variants:
                    keys |= {spelling_key(w) for w in v.lower().split()}
    return keys


def search_transcript(video_id: str, term: str, max_lines: int = 6) -> list[dict]:
    """Find transcript lines that contain the term (or any spelling of it)."""
    keys = _expand_term(term)
    keys = {k for k in keys if len(k) >= 2}
    hits = []
    for seg in load_transcript(video_id)["segments"]:
        words = re.findall(r"[a-z]+", seg.get("text_roman", "").lower())
        word_keys = {spelling_key(w) for w in words}
        found = keys & word_keys
        if found:
            hits.append({
                "segment_id": seg["id"],
                "start": seg["start"],
                "end": seg["end"],
                "time": span(seg["start"], seg["end"]),
                "text_roman": seg.get("text_roman", ""),
                "asr_status": seg.get("quality", {}).get("status", "unknown"),
                "score": len(found),
            })
    hits.sort(key=lambda h: (-h["score"], h["start"]))
    return sorted(hits[:max_lines], key=lambda h: h["start"])


def lines_between(video_id: str, t_start: float, t_end: float) -> list[dict]:
    """All transcript lines that overlap the time window (used by the validator)."""
    out = []
    for seg in load_transcript(video_id)["segments"]:
        if seg["end"] >= t_start and seg["start"] <= t_end:
            out.append({"segment_id": seg["id"], "start": seg["start"], "end": seg["end"],
                        "time": span(seg["start"], seg["end"]),
                        "text_roman": seg.get("text_roman", ""),
                        "asr_status": seg.get("quality", {}).get("status", "unknown")})
    return out


# ---------------------------------------------------------------- recipe text
def recipe_text(video_id: str) -> str:
    r = load_recipe(video_id)
    lines = [f"RECIPE: {r['title']}", "INGREDIENTS:"]
    for ing in r["ingredients"]:
        flag = "  (needs Dadi's check)" if ing.get("needs_review") else ""
        lines.append(f"- {ing['name']}: {ing['amount_text']} "
                     f"[first said at {format_time(ing['first_time_s'])}]{flag}")
    lines.append("STEPS:")
    for s in r["steps"]:
        flag = "  (needs Dadi's check)" if s.get("needs_review") else ""
        lines.append(f"{s['number']}. {span(s['start_s'], s['end_s'])} {s['instruction']}{flag}")
    return "\n".join(lines)


def tips_text(video_id: str) -> str:
    """Dadi's tips plus her 'how do I know it is done' signs, with times."""
    r = load_recipe(video_id)
    lines = []
    for t in r.get("tips", []):
        lines.append(f"TIP [{format_time(t['time_s'])}] \"{t['original']}\" = {t.get('english') or '?'}"
                     f" (confidence {t['confidence']})")
    for s in r["steps"]:
        if s.get("doneness_cue"):
            lines.append(f"DONE-SIGN [{format_time(s['start_s'])}] step {s['number']}: {s['doneness_cue']}")
    return "\n".join(lines) or "Dadi gave no tips in this video."


# ---------------------------------------------------------------- scaling
def _category(name: str) -> str:
    return load_lexicon()["cooking"]["ingredients"].get(name, {}).get("category", "")


def _fmt(x: float) -> str:
    return f"{x:.0f}" if x >= 10 else f"{x:.1f}".rstrip("0").rstrip(".")


def scale_recipe(video_id: str, factor: float) -> str:
    """
    Multiply the ingredient amounts by `factor` (2 = double, 0.5 = half).
    Rules (so we never invent amounts):
      * amount not stated     -> stays "not stated: ask Dadi"
      * vague ("andaaz se")   -> stays vague
      * spices, salt, sugar   -> NOT multiplied blindly: "adjust to taste"
      * cooking times         -> not multiplied (a bigger pot is slower, not 2x)
    """
    if not 0.1 <= factor <= 10:
        return "Please use a factor between 0.1 and 10 (2 = double, 0.5 = half)."
    r = load_recipe(video_id)
    lines = [f"Scaled x{_fmt(factor)} (original amounts as Dadi said them in brackets):"]
    for ing in r["ingredients"]:
        name = ing["name"]
        stated = [a for a in ing.get("amounts", []) if a.get("status") == "stated"
                  and a.get("min") is not None and a.get("range_unit")]
        when = f"[{format_time(ing['first_time_s'])}]"
        if not stated:
            lines.append(f"- {name}: {ing['amount_text']} (cannot scale) {when}")
            continue
        a = stated[0]
        lo, hi, unit = a["min"] * factor, a["max"] * factor, a["range_unit"]
        new = f"{_fmt(lo)} {unit}" if lo == hi else f"{_fmt(lo)} to {_fmt(hi)} {unit}"
        if _category(name) in TASTE_CATEGORIES or name in TASTE_NAMES:
            lines.append(f"- {name}: {new} if scaled exactly, but ADJUST TO TASTE: add a little "
                         f"less first, then taste (Dadi: {a['phrase']}) {when}")
        else:
            lines.append(f"- {name}: about {new} (Dadi: {a['phrase']}) {when}")
    lines.append("Cooking times: do NOT multiply. Use Dadi's signs (colour, ghee separating) instead.")
    return "\n".join(lines)


def dictionary_for(video_id: str, segment_ids: list[str]) -> str:
    """Our lexicon's meaning of the words in these lines (from Task 4), e.g. doodh = milk."""
    seen = {}
    for seg in load_transcript(video_id)["segments"]:
        if seg["id"] in segment_ids:
            for t in seg.get("terms", []):
                note = " (UNSURE: known mis-hearing)" if any("mis-hearing" in r for r in t.get("review_reasons", [])) else ""
                seen[t["heard"]] = f"{t['heard']} = {t['name']} ({t['type']}){note}"
    return "\n".join(seen.values()) or "(no dictionary words)"


def event_summary(event: dict) -> str:
    """One event in plain text, for the validator's prompt."""
    q = event.get("quantity") or {}
    ev = event["evidence"]
    parts = [f"id={event['id']}", f"type={event['type']}"]
    for key in ("ingredient", "action", "cue", "tip_english"):
        if event.get(key):
            parts.append(f"{key}={event[key]}")
    heat = event.get("heat") or {}
    if heat.get("level"):
        parts.append(f"heat={heat['level']}")
    if q.get("status"):
        parts.append(f"amount={q.get('phrase') or q['status']}")
    return (" ".join(parts) + f"\nheard at {span(ev['start'], ev['end'])}: \"{ev['text_roman']}\""
            f"\nwords used as evidence: \"{ev.get('evidence_words') or ''}\""
            f" (lowest Whisper word probability {ev.get('min_word_prob')})"
            f"\nconfidence {event['confidence']['level']} {event['confidence']['score']}: "
            + "; ".join(event["review"]["reasons"] or event["confidence"]["reasons"]))


if __name__ == "__main__":
    import sys
    vid = sys.argv[1] if len(sys.argv) > 1 else "gajar_ka_halwa"
    print("== search 'milk' ==")
    for h in search_transcript(vid, "milk"):
        print(h["time"], h["text_roman"])
    print("\n== recipe ==\n" + recipe_text(vid))
    print("\n== tips ==\n" + tips_text(vid))
    print("\n== scale x2 ==\n" + scale_recipe(vid, 2))