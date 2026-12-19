"""
Task 5.2 (step 2): Turn Task 4 results into Cooking Events, using RULES only.

No LLM yet. This file is the "bridge" between Task 4 and the schema:
  - Task 4 quantity     -> schema Quantity   (status stated / vague / not_stated)
  - Whisper segment     -> schema Evidence   (ids, times, text, ASR status)
  - all review flags    -> schema Review     (reasons + where they came from)

It also builds a first set of events from the lexicon alone:
  add_ingredient, action (incl. preparation), heat, timing ("15 minute"), doneness_cue.
(Tips need real understanding, so they come from the LLM in Task 5.3.)

Why build rule events at all?
  1. They are a safety net: if the LLM fails, we still have events.
  2. In Task 5.3 we can compare LLM events against them.

It reads   output/<video_id>/transcript.json  (after Task 4.2)
writes     output/<video_id>/events_rules.json (checked against the schema)
"""

import argparse
import json
import re
import sys
from pathlib import Path

from app.lexicon.lexicon import load_lexicon
from app.schemas.events import CookingEvent, EventsFile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

# Lexicon actions that are really about the flame, not an action
HEAT_ACTIONS = {"simmer": "low", "medium heat": "medium", "high heat": "high"}
# If one of these actions is in the line, a mentioned ingredient is being ADDED
ADDING_ACTIONS = {"add", "mix"}
# Preparation steps: the ingredient is being washed/peeled/cut, NOT added to the pan
PREP_ACTIONS = {"wash", "peel", "chop", "grate", "soak"}
# A time only counts as a cooking step if the line also has one of these
COOKING_ACTIONS = {"cook", "roast", "fry", "boil", "simmer", "medium heat", "high heat", "heat", "stir"}

# "ghee men" / "ghee mein" = IN the ghee (the pan's fat), not adding ghee
LOCATIVE_AFTER = r"(?:men|mein|me|main)"
# "bache hue ghee" = the remaining ghee, not a new addition
REMAINING_BEFORE = r"(?:bache|bacha|bachi|bachaa)\s+(?:hue|huye|hua|huaa)?\s*"

# "15 minute", "2-3 minute", "10 se 15 minat", "do ghante"
TIME_PATTERN = re.compile(
    r"\b(?P<a>\d+(?:\.\d+)?|[a-z]+)\s*(?:(?:-|se)\s*(?P<b>\d+(?:\.\d+)?|[a-z]+)\s*)?"
    r"(?P<unit>minutes?|minut|minat|mint|ment|lent|min|mins|ghanta|ghante)\b"
)

# Generic moisture-reduction cue pattern (applies to any curry, sabzi, halwa, gravy, etc.)
MOISTURE_CUE_PATTERN = re.compile(
    r"(?:paani|pani|water|moisture|liquid).{0,120}"
    r"(?:khushk|khooshk|khooshag|khushag|khushak|"
    r"sookh|sukh|sukhk|dry|evaporat).{0,50}"
    r"(?:(?:ho|hoke)\s*)?(?:jaane|jane|jae|jaaye|tak|until)"
)
MOISTURE_CUE_ENGLISH = "until the excess moisture has evaporated"


def detect_moisture_cue(text: str) -> str | None:
    """Return the matched moisture-evaporation phrase if present in text, else None."""
    match = MOISTURE_CUE_PATTERN.search((text or "").lower())
    return match.group(0).strip() if match else None

# ---------------------------------------------------------------------------
# 1. Converters: Task 4 data -> schema pieces
# ---------------------------------------------------------------------------

def _source_of(reason: str) -> str:
    """Was this doubt caused by speech recognition, our word matching, or our event rules?"""
    if "Whisper" in reason or "quality check" in reason or "mis-hearing" in reason:
        return "asr"
    if reason == "quantity not stated":
        return "rules"
    return "lexicon"


def make_review(seg: dict, items: list) -> dict:
    """Collect every review reason from the segment and from the terms/quantities used."""
    reasons, sources = [], []
    quality = seg.get("quality", {})
    status = quality.get("status")
    if status == "suspicious":
        reasons.append("line marked suspicious in quality check")
        sources.append("asr")
    elif status == "check":
        detail = "; ".join(quality.get("reasons", [])) or "some words unsure"
        reasons.append(f"line marked 'check' in quality check ({detail})")
        sources.append("asr")
    for item in items:
        for r in item.get("review_reasons", []):
            r = r.removeprefix("ingredient: ")   # same doubt can arrive via the quantity too
            if r not in reasons:
                reasons.append(r)
                sources.append(_source_of(r))
    return {"needs_review": bool(reasons), "reasons": reasons, "sources": sorted(set(sources))}


def make_evidence(seg: dict, items: list) -> dict:
    """Where this event comes from: segment, times, text, ASR status, lowest word probability."""
    probs = [i["word_prob"] for i in items if i.get("word_prob") is not None]
    return {
        "segment_ids": [seg["id"]],
        "start": seg["start"],
        "end": seg["end"],
        "text": seg["text"],
        "text_roman": seg.get("text_roman"),
        "evidence_words": " ".join(i.get("heard") or i.get("phrase") or "" for i in items).strip() or None,
        "asr_status": seg.get("quality", {}).get("status"),
        "min_word_prob": min(probs) if probs else None,
    }


def quantity_from_task4(q: dict) -> dict:
    """Task 4 quantity -> schema Quantity."""
    return {
        "status": "vague" if q["vague"] else "stated",
        "phrase": q["phrase"],
        "number": q.get("number"),
        "unit": None if q.get("unit") == "count" else q.get("unit"),
        "range_unit": "count" if q.get("unit") == "count" else q.get("range_unit"),
        "min": q.get("min", q.get("number") if q.get("unit") == "count" else None),
        "max": q.get("max", q.get("number") if q.get("unit") == "count" else None),
        "beginner": q.get("beginner"),
        "from_lexicon": True,
    }



def parse_durations(text_roman: str, numbers: dict):
    """Find cooking durations, including compound Hinglish numbers."""
    text = (text_roman or "").lower()

    unit_pattern = (
        r"minutes?|minut|minat|mint|ment|lent|min|mins|ghanta|ghante"
    )

    number_lookup = {}
    for name, entry in numbers.items():
        for variant in entry["variants"]:
            number_lookup[variant] = (name, float(entry["value"]))

    offsets = {
        "three quarter": -0.25,
        "one and quarter": 0.25,
        "and a half": 0.5,
    }

    number_pattern = r"\d+(?:\.\d+)?|[a-z]+"

    pattern = re.compile(
        rf"\b(?P<a>{number_pattern})"
        rf"(?:\s+(?P<base>(?!se\b){number_pattern}))?"
        rf"(?:\s*(?:-|se)\s*(?P<b>{number_pattern}))?"
        rf"\s*(?P<unit>{unit_pattern})\b"
    )

    def to_number(word):
        if word is None:
            return None
        if re.fullmatch(r"\d+(?:\.\d+)?", word):
            return float(word)
        found = number_lookup.get(word)
        return found[1] if found else None

    durations = []

    for match in pattern.finditer(text):
        a = match["a"]
        base = match["base"]
        b = match["b"]

        first = number_lookup.get(a)

        if first is None and not re.fullmatch(r"\d+(?:\.\d+)?", a):
            continue

        value = to_number(a)
        if value is None:
            continue

        # Compound forms: paune do, sava das, saadhe paanch.
        if base is not None:
            if first is None:
                continue

            name = first[0]
            base_value = to_number(base)

            if name not in offsets or base_value is None:
                continue

            value = base_value + offsets[name]

        # A range such as "10 se 15 minute".
        if b is not None:
            if base is not None:
                continue
            upper = to_number(b)
            if upper is None:
                continue
        else:
            upper = value

        factor = 60 if match["unit"].startswith("ghant") else 1

        durations.append({
            "phrase": match.group(0).strip(),
            "min_minutes": value * factor,
            "max_minutes": upper * factor,
            "until_cue": False
        })

    return durations



def is_not_an_addition(term: dict, text_roman: str) -> bool:
    """True for "ghee men ..." (in the ghee) or "bache hue ghee" (the remaining ghee)."""
    heard = re.escape(term["heard"])
    text = text_roman.lower()
    return bool(re.search(rf"\b{heard}\s+{LOCATIVE_AFTER}\b", text)
                or re.search(rf"\b{REMAINING_BEFORE}{heard}\b", text))


# ---------------------------------------------------------------------------
# 2. Build rule-based events for one segment
# ---------------------------------------------------------------------------

def rule_events_for_segment(seg: dict, lex: dict) -> list:
    terms = seg.get("terms", [])
    quantities = seg.get("quantities", [])
    events = []

    def add(event_type, items, **fields):
        events.append({"type": event_type, **fields,
                       "evidence": make_evidence(seg, items),
                       "review": make_review(seg, items)})

    actions = [t for t in terms if t["type"] == "action"]
    action_names = {t["name"] for t in actions}
    is_adding = bool(action_names & ADDING_ACTIONS)
    prep = [t for t in actions if t["name"] in PREP_ACTIONS]
    text_roman = seg.get("text_roman", "")

    # Preparation line ("aadha kilo gajar dhokar cheel lenge"): one action event per
    # prep step, carrying the ingredient and its quantity. NOT an add_ingredient.
    if prep and not is_adding:
        ingredient_terms = [t for t in terms if t["type"] == "ingredient"]
        quantity_used = set()
        for p in prep:
            for ing in ingredient_terms or [None]:
                items = [p] + ([ing] if ing else [])
                fields = {"action": p["name"]}
                if ing:
                    fields["ingredient"] = ing["name"]
                    linked = [q for q in quantities if q.get("ingredient") == ing["name"]]
                    # the amount goes on the FIRST prep step only, so it is never counted twice
                    if linked and ing["name"] not in quantity_used:
                        fields["quantity"] = quantity_from_task4(linked[0])
                        items.append(linked[0])
                        quantity_used.add(ing["name"])
                add("action", items, **fields)
        prep_done = True
    else:
        prep_done = False

    # add_ingredient: an ingredient with a linked quantity, or any ingredient in an "add" line
    done = set()
    for t in terms:
        if prep_done or t["type"] != "ingredient" or t["name"] in done:
            continue
        if is_not_an_addition(t, text_roman):
            continue  # "bache hue ghee men" = the ghee already in the pan
        linked = [q for q in quantities if q.get("ingredient") == t["name"]]
        if not linked and not is_adding:
            continue  # just a mention ("aaj gajar ka halwa banaenge"), not an addition
        done.add(t["name"])
        if linked:
            q = linked[0]
            add("add_ingredient", [t, q], ingredient=t["name"], action="add",
                quantity=quantity_from_task4(q))
        else:
            review_item = {"review_reasons": t["review_reasons"] + ["quantity not stated"],
                           "word_prob": t["word_prob"], "heard": t["heard"]}
            add("add_ingredient", [review_item], ingredient=t["name"], action="add",
                quantity={"status": "not_stated"})

    # heat and plain actions
    for t in actions:
        if t["name"] in PREP_ACTIONS and prep_done:
            continue  # already added above, with its ingredient
        if t["name"] in HEAT_ACTIONS:
            add("heat", [t], heat={"level": HEAT_ACTIONS[t["name"]], "phrase": t["heard"]})
        elif t["name"] not in ADDING_ACTIONS or not done:
            add("action", [t], action=t["name"])

    # doneness cues
    has_cue = False
    for t in terms:
        if t["type"] == "doneness_cue":
            has_cue = True
            english = lex["cooking"]["doneness_cues"][t["name"]]["english"]
            add("doneness_cue", [t], cue=t["heard"], cue_english=english,
                duration={"phrase": t["heard"], "until_cue": True})

    if not has_cue:
        moisture_phrase = detect_moisture_cue(text_roman)
        if moisture_phrase:
            add(
                "doneness_cue",
                [{"heard": moisture_phrase, "review_reasons": []}],
                cue=moisture_phrase,
                cue_english=MOISTURE_CUE_ENGLISH,
                duration={"phrase": moisture_phrase, "until_cue": True},
            )

    # timing: "15 minute" - only when the line is really about cooking.
    # "sirf 10 minut mein banaaiye" (an intro claim) has no cooking action, so it is skipped.
    durations = parse_durations(text_roman, lex["andaaz"]["numbers"])
    if action_names & COOKING_ACTIONS:
        for duration in durations:
            add("timing", [{"heard": duration["phrase"], "review_reasons": []}], duration=duration)

    return events


def build_rule_events(transcript: dict, video_id: str) -> EventsFile:
    lex = load_lexicon()
    raw = []
    for seg in transcript["segments"]:
        raw.extend(rule_events_for_segment(seg, lex))
    events = []
    for n, e in enumerate(raw, start=1):
        events.append(CookingEvent(id=f"evt_{n:04d}", **e))   # schema check happens here
    return EventsFile(video_id=video_id, asr_model=transcript.get("model"), events=events)


def main():
    parser = argparse.ArgumentParser(description="Build rule-based cooking events from Task 4 results")
    parser.add_argument("video_id", help="Folder name inside output/, e.g. gajar_ka_halwa")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run_dir = Path(args.output_dir) / args.video_id
    transcript = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))
    if not transcript.get("normalized"):
        sys.exit("ERROR: run Task 4.2 first: python -m app.lexicon.normalize " + args.video_id)

    events_file = build_rule_events(transcript, args.video_id)
    out = run_dir / "events_rules.json"
    out.write_text(events_file.model_dump_json(indent=2), encoding="utf-8")

    from app.audio.transcribe import format_time
    print(f"Done! {events_file.event_count} rule-based events, all valid against the schema.\n")
    for e in events_file.events:
        if e.type == "action":
            what = f"{e.action} {e.ingredient or ''}".strip()
        else:
            what = e.ingredient or (e.heat.level if e.heat else "") or e.cue or \
                (e.duration.phrase if e.duration else "")
        qty = ""
        if e.quantity:
            qty = f" | {e.quantity.status}" + (f": {e.quantity.phrase}" if e.quantity.phrase else "")
        flag = "  REVIEW: " + "; ".join(e.review.reasons) if e.review.needs_review else ""
        print(f"  [{format_time(e.evidence.start)}] {e.type:<15} {what}{qty}{flag}")

    unassigned = [q for s in transcript["segments"] for q in s.get("quantities", []) if q.get("ingredient") is None]
    print(f"\nQuantities with no clear ingredient (left for the LLM step): {len(unassigned)}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
