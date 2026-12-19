"""
Task 5.3: Cooking events from the local LLM (Qwen via Ollama), checked and merged.

What happens for every transcript line:
  1. Build a prompt: the line (Roman + original), the line before it (context only),
     and the Task 4 words/quantities our lexicon already found (as hints).
  2. Ask Qwen to fill the small LLMSegmentResult form (Task 5.2 schema).
  3. GROUNDING: our code checks every LLM answer against the real line.
       - evidence words, quantities, times and cues must really be in the line
       - an ingredient must be mentioned in THIS line (not guessed from context)
       - Task 4 rules win: "ghee men", "bache hue ghee", preparation lines and
         intro time claims can never become additions/timings
     Anything that fails is DROPPED, with the reason written to the report.
  4. MERGE with the rule events from Task 5.2:
       - same event found by both  -> one event, found_by = ["rules", "llm"]
       - only the LLM found it      -> kept, but needs_review ("found only by the LLM")
       - only the rules found it    -> kept as it was
  5. Save events_llm.json (valid against the schema) and a readable report.

Lines marked "suspicious" in Task 3.3 are NOT sent to the LLM.
If the LLM fails on a line, that line keeps its rule events (nothing is lost).
LLM answers are cached, so re-running is fast and gives the same result.

It reads   output/<video_id>/transcript.json   (after Task 4.2)
writes     output/<video_id>/events_llm.json
           output/<video_id>/events_llm_report.txt
           output/<video_id>/llm_cache.json
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from app.audio.hinglish import to_roman
from app.events.from_lexicon import (
    ADDING_ACTIONS, COOKING_ACTIONS, MOISTURE_CUE_ENGLISH, PREP_ACTIONS,
    detect_moisture_cue, is_not_an_addition, make_evidence, make_review,
    parse_durations, quantity_from_task4, rule_events_for_segment,
)
from app.lexicon.lexicon import load_lexicon
from app.lexicon.normalize import _find, build_matchers, spelling_key
from app.llm.ollama_client import ask_json, check_ollama, get_model_name
from app.schemas.events import CookingEvent, EventsFile, LLMSegmentResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"


def parse_duration(text_roman: str, numbers: dict):
    """Task 5.3 adapter: return the first parsed duration, if any."""
    durations = parse_durations(text_roman, numbers)
    return durations[0] if durations else None

PROMPT_VERSION = "5.3-v4"      # change this when the prompt changes: old cache entries are then ignored
EVIDENCE_MIN_OVERLAP = 0.6     # at least 60% of the LLM's evidence words must be in the line
LLM_ONLY_REASON = "found only by the LLM, not confirmed by lexicon rules"
TURN_OFF_WORDS = {"turn off", "switch off", "off", "turn off gas", "turn off heat", "stop heat"}

SYSTEM_PROMPT = """You extract cooking events from ONE line of a Hindi/Hinglish cooking video transcript.
The speaker is a grandmother (Dadi) cooking at home. The transcript may contain recognition errors.

Event types:
- add_ingredient: an ingredient is put into the pan or dish in this line.
  NOT an addition: washing/peeling/cutting it (that is "action"), cooking IN it ("tel mein", "ghee mein"),
  "bache hue tel/ghee" (remaining fat), or just naming the dish.
- action: a cooking or preparation step. Use a short English verb: wash, peel, grate, chop,
  stir, roast, fry, boil, cook, mix, cover, garnish, cool, soak, heat.
- heat: flame level. dheemi/dhimi aanch = low, madhyam aanch = medium, tez aanch = high, gas band = off.
- timing: how long THIS step takes, e.g. "15 minute tak". Not total recipe time in an introduction.
- doneness_cue: a sign that the step is done, e.g. "jab tak tel chhod de", "gaadha ho jaaye".
- tip: advice or a reason, e.g. "warna neeche lag jaayega" (otherwise it will stick to the bottom),
  "isse swaad achha aata hai" (this makes it tasty), "ghabraana nahin" (don't worry).

Rules:
1. Use ONLY the CURRENT LINE. The previous line is context only: never take events from it.
2. Copy quantity_phrase, duration_phrase, cue_phrase and evidence_words EXACTLY from the current line
   (Roman spelling). Never translate, correct or invent them. Preserve numeric ranges exactly
   (for example, "3-4" or "1 se 2"); never collapse a range to one endpoint.
3. If no amount is spoken for an ingredient, quantity_phrase must be null. Never guess an amount.
   A duration (minute/minut/ment/lent/second/hour/day) is timing, NEVER an ingredient amount.
4. Introductions, promises like "sirf 10 minute mein", greetings, "like/subscribe", talk about the
   video, and chatter: return {"events": []}.
5. ingredient: plain English name (onion, tomato, cumin, turmeric, potato, ghee, milk, sugar,
   cardamom, cashew, almond, ...). Only if it is spoken in the current line.
6. When unsure, return fewer events. An empty list is a good answer.

Examples:
Line: "namaste doston, aaj sirf 10 minute mein lajawab sabzi banaaenge"
{"events": []}

Line: "aadha kilo aaloo dhokar chheel lenge aur baareek kaat lenge"
{"events": [
 {"type": "action", "action": "wash", "ingredient": "potato", "quantity_phrase": "aadha kilo", "evidence_words": "aadha kilo aaloo dhokar"},
 {"type": "action", "action": "peel", "ingredient": "potato", "evidence_words": "chheel lenge"},
 {"type": "action", "action": "chop", "ingredient": "potato", "evidence_words": "baareek kaat lenge"}]}

Line: "do chammach tel daalo aur dheemi aanch par jeera 2 minute bhuno, warna jal jaayega"
{"events": [
 {"type": "add_ingredient", "ingredient": "oil", "quantity_phrase": "do chammach", "action": "add", "evidence_words": "do chammach tel daalo"},
 {"type": "heat", "heat_level": "low", "evidence_words": "dheemi aanch par"},
 {"type": "add_ingredient", "ingredient": "cumin", "quantity_phrase": null, "action": "add", "evidence_words": "jeera"},
 {"type": "action", "action": "roast", "ingredient": "cumin", "evidence_words": "jeera 2 minute bhuno"},
 {"type": "timing", "duration_phrase": "2 minute", "evidence_words": "2 minute bhuno"},
 {"type": "tip", "tip_english": "Otherwise it will burn.", "evidence_words": "warna jal jaayega"}]}

Line: "bache hue ghee mein kaaju baadaam bhoon lo"
{"events": [
 {"type": "action", "action": "roast", "ingredient": "cashew", "evidence_words": "kaaju baadaam bhoon lo"},
 {"type": "action", "action": "roast", "ingredient": "almond", "evidence_words": "kaaju baadaam bhoon lo"}]}
"""


# ---------------------------------------------------------------------------
# 1. Prompt and cache
# ---------------------------------------------------------------------------

def build_user_prompt(seg: dict, prev_seg: dict | None) -> str:
    lines = []
    if prev_seg:
        lines.append(f'Previous line (context only): "{prev_seg.get("text_roman", prev_seg["text"])}"')
    lines.append(f'CURRENT LINE (Roman): "{seg.get("text_roman", seg["text"])}"')
    if seg.get("text_roman") and seg["text"] != seg["text_roman"]:
        lines.append(f'CURRENT LINE (original script): "{seg["text"]}"')
    hints = [f"{t['name']} = '{t['heard']}' ({t['type'].replace('_', ' ')})" for t in seg.get("terms", [])]
    if hints:
        lines.append("Words our dictionary recognised in the current line: " + "; ".join(hints))
    for q in seg.get("quantities", []):
        owner = q.get("ingredient") or "unclear ingredient"
        lines.append(f"Amount found by word order: '{q['phrase']}' -> {owner}")
    lines.append("Return the events for the CURRENT LINE only.")
    return "\n".join(lines)


def cache_key(model: str, seg: dict, user_prompt: str) -> str:
    raw = "|".join([PROMPT_VERSION, model, seg["id"], user_prompt])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 2. Grounding helpers: is what the LLM said really in the line?
# ---------------------------------------------------------------------------

def tokens_of(text: str) -> list:
    """'Do Chammach, ghee!' -> ['do', 'chamach', 'ghe'] (spelling keys, Roman)."""
    roman = to_roman(text or "").lower()
    return [spelling_key(w) for w in re.findall(r"\w+", roman)]


def overlap(phrase: str, line_tokens: list) -> float:
    """Share of the phrase's words that appear in the line (0.0 to 1.0)."""
    words = tokens_of(phrase)
    if not words:
        return 0.0
    return sum(1 for w in words if w in line_tokens) / len(words)


def canonical_ingredient(name: str, lex: dict, matchers: dict):
    """Map the LLM's English name to our lexicon key ('cashews' -> 'cashew'). None if unknown."""
    if not name:
        return None
    n = name.lower().strip()
    ingredients = lex["cooking"]["ingredients"]
    for candidate in (n, n.rstrip("s"), n.removesuffix("es")):
        if candidate in ingredients:
            return candidate
        for key, entry in ingredients.items():
            if entry.get("hindi", "").lower() == candidate:
                return key
        found = _find(candidate, matchers, allow_fuzzy=False)
        if found:
            for m in found[1]:
                if m["type"] == "ingredient":
                    return m["name"]
    return None


def canonical_action(name: str, lex: dict, matchers: dict) -> str | None:
    if not name:
        return None
    n = name.lower().strip()
    actions = lex["cooking"]["actions"]
    synonyms = {"saute": "roast", "sauté": "roast", "cut": "chop", "slice": "chop", "put": "add",
                "pour": "add", "combine": "mix", "stirring": "stir", "cooking": "cook", "boiling": "boil",
                "roasting": "roast", "frying": "fry", "mixing": "mix", "grating": "grate", "peeling": "peel",
                "washing": "wash", "chopping": "chop", "simmer": "simmer"}
    if n in actions:
        return n
    if n in synonyms:
        return synonyms[n]
    found = _find(n, matchers, allow_fuzzy=False)
    if found:
        for m in found[1]:
            if m["type"] == "action":
                return m["name"]
    return n  # keep the LLM's verb; schema allows free text for actions


def find_task4_quantity(phrase: str, seg: dict):
    """Find the Task 4 quantity whose phrase matches the LLM's quantity phrase."""
    want = " ".join(tokens_of(phrase))
    for q in seg.get("quantities", []):
        have = " ".join(tokens_of(q["phrase"]))
        if want and (want == have or have in want or want in have):
            return q
    return None


# ---------------------------------------------------------------------------
# 3. Turn ONE LLM event into a schema event (or drop it, with a reason)
# ---------------------------------------------------------------------------

def convert_llm_event(le: dict, seg: dict, lex: dict, matchers: dict, line_tokens: list,
                      segment_llm_actions: set):
    """Return (event_dict, None) if kept, or (None, reason) if dropped."""
    etype = le["type"]
    evidence_words = le.get("evidence_words") or ""
    if overlap(evidence_words, line_tokens) < EVIDENCE_MIN_OVERLAP:
        return None, f"evidence words '{evidence_words}' are not in the line"

    terms = seg.get("terms", [])
    term_by_ingredient = {t["name"]: t for t in terms if t["type"] == "ingredient"}
    seg_actions = {t["name"] for t in terms if t["type"] == "action"}
    items = []            # Task 4 terms/quantities used, for evidence + review
    extra_reasons = []    # LLM-specific doubts

    # ---- ingredient: must be spoken in THIS line ----
    ingredient = None
    if le.get("ingredient"):
        canon = canonical_ingredient(le["ingredient"], lex, matchers)
        if canon and canon in term_by_ingredient:
            ingredient = canon
            items.append(term_by_ingredient[canon])
        elif canon:
            # a known ingredient the lexicon did NOT hear in this line -> taken from context or invented
            if etype == "add_ingredient":
                return None, f"ingredient '{le['ingredient']}' is not spoken in this line"
            extra_reasons.append(f"LLM named '{le['ingredient']}' but it is not spoken in this line: removed")
        else:
            # an ingredient our lexicon does not know at all: keep, but flag it
            ingredient = le["ingredient"].lower().strip()
            extra_reasons.append(f"ingredient '{ingredient}' is not in the lexicon: please check the line")

    # ---- quantity: copied from Task 4 when possible, never invented ----
    def build_quantity():
        phrase = le.get("quantity_phrase")
        if not phrase:
            return {"status": "not_stated"}, ["quantity not stated"]

        # A time expression must never be interpreted as an ingredient amount.
        time_units = r"(?:minutes?|mins?|minut|minat|mint|ment|lent|min|seconds?|secs?|hours?|hrs?|days?)"
        if re.search(rf"\b{time_units}\b", phrase.lower()):
            return {"status": "not_stated"}, [
                f"'{phrase}' is a time expression, not an ingredient quantity: amount removed"]

        q = find_task4_quantity(phrase, seg)
        if q is not None:
            # Only trust an amount when Task 4's word-order linker assigned it
            # to the same ingredient. The LLM cannot claim an unlinked duration/amount.
            linked_ingredient = q.get("ingredient")
            if not linked_ingredient:
                return {"status": "not_stated"}, [
                    f"amount '{q['phrase']}' has no reliable ingredient link in Task 4: LLM assignment to {ingredient} rejected"]
            if ingredient and linked_ingredient != ingredient:
                return {"status": "not_stated"}, [
                    f"LLM linked '{phrase}' to {ingredient}, but word order links it to {linked_ingredient}: amount removed"]
            items.append(q)
            return quantity_from_task4(q), []

        # An exact phrase that Task 4 did not recognize is retained as an
        # uncertainty, never silently converted into a trusted numeric amount.
        if overlap(phrase, line_tokens) == 1.0:
            return ({"status": "not_stated", "phrase": phrase},
                    [f"amount '{phrase}' occurs in the line but Task 4 did not normalize it: please review"])
        return {"status": "not_stated"}, [f"LLM amount '{phrase}' is not in the line: removed"]

    line_roman = seg.get("text_roman", "")
    has_moisture_cue = detect_moisture_cue(line_roman or seg.get("text", "")) is not None

    fields = {}
    if etype == "add_ingredient":
        if not ingredient:
            return None, "add_ingredient without a spoken ingredient"
        term = term_by_ingredient.get(ingredient)
        if term and is_not_an_addition(term, line_roman):
            return None, f"rules: '{term['heard']}' is not being added here (in / remaining)"
        if ingredient == "water" and has_moisture_cue and not (seg_actions & ADDING_ACTIONS):
            return None, "rules: 'water' here refers to moisture evaporating, not an addition"
        if (seg_actions & PREP_ACTIONS) and not (seg_actions & ADDING_ACTIONS):
            return None, "rules: this is a preparation line, not an addition"
        quantity, notes = build_quantity()
        extra_reasons += notes
        fields = {"ingredient": ingredient, "action": "add", "quantity": quantity}

    elif etype == "action" and (le.get("action") or "").lower().replace("_", " ") in TURN_OFF_WORDS:
        # "gas band karo": the LLM sometimes calls this an action; it is a heat event
        etype = "heat"
        fields = {"heat": {"level": "off", "phrase": evidence_words}}

    elif etype == "action":
        action = canonical_action(le.get("action"), lex, matchers)
        if not action:
            return None, "action without a verb"
        fields = {"action": action}
        if ingredient and not (action == "cook" and ingredient == "water" and has_moisture_cue):
            fields["ingredient"] = ingredient
            if le.get("quantity_phrase"):
                quantity, notes = build_quantity()
                if quantity["status"] != "not_stated":
                    fields["quantity"] = quantity
                extra_reasons += [n for n in notes if n != "quantity not stated"]
        elif ingredient == "water" and action == "cook" and has_moisture_cue:
            items = [item for item in items if item.get("name") != "water"]

    elif etype == "heat":
        level = le.get("heat_level") or "unknown"
        heat = {"level": level, "phrase": evidence_words}
        temp = le.get("temperature_c")
        if temp is not None:
            if str(int(temp)) in re.findall(r"\d+", line_roman):
                heat["temperature_c"] = temp
            else:
                extra_reasons.append(f"LLM temperature {temp} is not in the line: removed")
        fields = {"heat": heat}

    elif etype == "timing":
        phrase = le.get("duration_phrase")
        if not phrase or overlap(phrase, line_tokens) < 1.0:
            return None, f"time '{phrase}' is not in the line"
        if not ((seg_actions | segment_llm_actions) & COOKING_ACTIONS):
            return None, f"rules: '{phrase}' has no cooking verb in the line (intro claim?)"
        duration = parse_duration(phrase, lex["andaaz"]["numbers"]) or {"phrase": phrase}
        if " tak" in f" {phrase.lower()}" and duration.get("min_minutes") is None:
            duration["until_cue"] = True
        fields = {"duration": duration}

    elif etype == "doneness_cue":
        phrase = le.get("cue_phrase") or evidence_words
        if overlap(phrase, line_tokens) < EVIDENCE_MIN_OVERLAP:
            return None, f"cue '{phrase}' is not in the line"
        cue_terms = [t for t in terms if t["type"] == "doneness_cue"]
        if cue_terms:
            english = lex["cooking"]["doneness_cues"][cue_terms[0]["name"]]["english"]
            items.append(cue_terms[0])
        elif detect_moisture_cue(phrase) or has_moisture_cue:
            english = MOISTURE_CUE_ENGLISH
        else:
            english = None
        fields = {"cue": phrase, "cue_english": english, "duration": {"phrase": phrase, "until_cue": True}}

    elif etype == "tip":
        fields = {"tip_original": evidence_words or seg.get("text_roman") or seg["text"],
                  "tip_english": le.get("tip_english")}

    evidence = make_evidence(seg, items)
    evidence["evidence_words"] = evidence_words
    review = make_review(seg, items)
    for r in extra_reasons:
        if r not in review["reasons"]:
            review["reasons"].append(r)
            review["sources"] = sorted(set(review["sources"]) | {"rules" if r == "quantity not stated" else "llm"})
    review["needs_review"] = bool(review["reasons"])
    return {"type": etype, **fields, "evidence": evidence, "review": review}, None


# ---------------------------------------------------------------------------
# 4. Merge rule events and LLM events for one line
# ---------------------------------------------------------------------------

def match_key(e: dict) -> tuple:
    if e["type"] == "add_ingredient":
        return ("add_ingredient", e.get("ingredient"))
    if e["type"] == "action":
        return ("action", e.get("action"))
    if e["type"] == "heat":
        return ("heat", e["heat"]["level"])
    return (e["type"],)  # timing / doneness_cue / tip: one of each per line is the usual case


def merge_segment(rule_events: list, llm_events: list) -> list:
    for e in rule_events:
        e["found_by"] = ["rules"]
    merged = list(rule_events)
    for le in llm_events:
        partner = None
        for re_ in merged:
            if match_key(re_) != match_key(le) or "llm" in re_["found_by"]:
                continue
            # for actions, ingredients must agree when both have one
            if le["type"] == "action" and re_.get("ingredient") and le.get("ingredient") \
                    and re_["ingredient"] != le["ingredient"]:
                continue
            partner = re_
            break
        if partner is None:
            le["found_by"] = ["llm"]
            le["review"]["reasons"].append(LLM_ONLY_REASON)
            le["review"]["sources"] = sorted(set(le["review"]["sources"]) | {"llm"})
            le["review"]["needs_review"] = True
            merged.append(le)
            continue
        # both found it: keep the rule event (exact lexicon facts), learn from the LLM
        partner["found_by"] = ["rules", "llm"]
        rq, lq = partner.get("quantity"), le.get("quantity")
        if rq and rq["status"] == "not_stated" and lq and lq["status"] != "not_stated":
            partner["quantity"] = lq
            partner["review"]["reasons"] = [r for r in partner["review"]["reasons"] if r != "quantity not stated"]
        for r in le["review"]["reasons"]:
            if r not in partner["review"]["reasons"] and r != "quantity not stated":
                partner["review"]["reasons"].append(r)
        partner["review"]["sources"] = sorted(set(partner["review"]["sources"]) | set(le["review"]["sources"]))
        partner["review"]["needs_review"] = bool(partner["review"]["reasons"])
        if le["type"] == "tip" and not partner.get("tip_english"):
            partner["tip_english"] = le.get("tip_english")
        if le["type"] == "action" and le.get("ingredient") and not partner.get("ingredient"):
            partner["ingredient"] = le["ingredient"]
    return merged


# ---------------------------------------------------------------------------
# 5. Run the whole transcript
# ---------------------------------------------------------------------------

def describe_llm_event(le: dict) -> str:
    """Short label for the report, e.g. 'action: roast (cashew)'."""
    t = le["type"]
    if t == "add_ingredient":
        detail = f"{le.get('ingredient')}" + (f" '{le['quantity_phrase']}'" if le.get("quantity_phrase") else "")
    elif t == "action":
        detail = f"{le.get('action')}" + (f" ({le['ingredient']})" if le.get("ingredient") else "")
    elif t == "heat":
        detail = f"{le.get('heat_level')}"
    elif t == "timing":
        detail = f"'{le.get('duration_phrase')}'"
    elif t == "doneness_cue":
        detail = f"'{le.get('cue_phrase') or le.get('evidence_words')}'"
    else:
        detail = f"'{le.get('evidence_words')}' = {le.get('tip_english')}"
    return f"{t}: {detail}"


def extract_llm_events(transcript: dict, video_id: str, run_dir: Path, model: str,
                       use_cache: bool = True, limit: int | None = None):
    lex = load_lexicon()
    matchers = build_matchers(lex["lookup"])
    cache_path = run_dir / "llm_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if (use_cache and cache_path.exists()) else {}

    all_events, report, stats = [], [], {"sent": 0, "cached": 0, "skipped": 0, "failed": 0,
                                         "llm_raw": 0, "llm_kept": 0, "llm_dropped": 0, "seconds": 0.0}
    segments = transcript["segments"][:limit] if limit else transcript["segments"]
    from app.audio.transcribe import format_time

    for i, seg in enumerate(segments):
        rule_events = rule_events_for_segment(seg, lex)
        header = f"[{format_time(seg['start'])}] {seg.get('text_roman', seg['text'])}"
        status = seg.get("quality", {}).get("status")

        if status == "suspicious":
            stats["skipped"] += 1
            report += [header, "    LLM: skipped (line marked suspicious in Task 3.3)"]
            all_events += merge_segment(rule_events, [])
            continue

        prev = transcript["segments"][i - 1] if i > 0 else None
        prompt = build_user_prompt(seg, prev)
        key = cache_key(model, seg, prompt)
        try:
            if key in cache:
                raw = cache[key]["events"]
                stats["cached"] += 1
                took = "cached"
            else:
                t0 = time.time()
                raw = ask_json(SYSTEM_PROMPT, prompt, LLMSegmentResult, model=model)["events"]
                secs = time.time() - t0
                stats["seconds"] += secs
                stats["sent"] += 1
                took = f"{secs:.1f}s"
                cache[key] = {"segment_id": seg["id"], "line": seg.get("text_roman"), "events": raw}
                cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as err:  # Ollama down, timeout, broken answer...
            stats["failed"] += 1
            report += [header, f"    LLM FAILED ({err}); kept rule events only"]
            all_events += merge_segment(rule_events, [])
            continue

        print(f"  {i + 1}/{len(segments)} {seg['id']} ({took}): {len(raw)} LLM event(s)")
        stats["llm_raw"] += len(raw)
        line_tokens = tokens_of(seg.get("text_roman") or seg["text"])
        llm_actions = {canonical_action(le.get("action"), lex, matchers) for le in raw if le.get("action")}
        kept, lines = [], []
        for le in raw:
            event, why = convert_llm_event(le, seg, lex, matchers, line_tokens, llm_actions)
            label = describe_llm_event(le)
            if event is None:
                stats["llm_dropped"] += 1
                lines.append(f"    LLM dropped  {label}  <- {why}")
            else:
                stats["llm_kept"] += 1
                kept.append(event)
                lines.append(f"    LLM kept     {label}")
        merged = merge_segment(rule_events, kept)
        report.append(header)
        report += lines or ["    LLM: no events (chatter / intro)"]
        for e in merged:
            report.append(f"    -> {e['type']:<15} found_by={'+'.join(e['found_by'])}"
                          + (f"  REVIEW: {'; '.join(e['review']['reasons'])}" if e['review']['needs_review'] else ""))
        all_events += merged

    all_events.sort(key=lambda e: e["evidence"]["start"])
    events = [CookingEvent(id=f"evt_{n:04d}", **e) for n, e in enumerate(all_events, start=1)]
    events_file = EventsFile(video_id=video_id, llm_model=model, asr_model=transcript.get("model"), events=events)
    return events_file, report, stats


def build_llm_summary(events_file: EventsFile, stats: dict) -> list[str]:
    counts = {}
    for e in events_file.events:
        tag = "+".join(e.found_by)
        counts[tag] = counts.get(tag, 0) + 1
    return [
        f"Lines: {stats['sent']} sent to LLM, {stats['cached']} from cache, "
        f"{stats['skipped']} skipped (suspicious), {stats['failed']} failed",
        f"LLM time: {stats['seconds']:.0f} s",
        f"LLM events: {stats['llm_raw']} proposed, {stats['llm_kept']} kept, {stats['llm_dropped']} dropped by grounding",
        f"Final events: {events_file.event_count} (" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) + ")",
        f"Needs review: {sum(1 for e in events_file.events if e.review.needs_review)}",
    ]


def main():
    parser = argparse.ArgumentParser(description="Task 5.3: LLM cooking events, grounded and merged with rule events")
    parser.add_argument("video_id", help="Folder name inside output/, e.g. gajar_ka_halwa")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model", default=None, help="Ollama model (default: OLLAMA_MODEL in .env or qwen3 4b)")
    parser.add_argument("--no-cache", action="store_true", help="Ask the LLM again for every line")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N lines (for quick tests)")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run_dir = Path(args.output_dir) / args.video_id
    transcript = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))
    if not transcript.get("normalized"):
        sys.exit("ERROR: run Task 4.2 first: python -m app.lexicon.normalize " + args.video_id)

    model = args.model or get_model_name()
    check_ollama(model)
    print(f"Task 5.3: reading {len(transcript['segments'])} lines with {model} (first call loads the model)...")

    events_file, report, stats = extract_llm_events(transcript, args.video_id, run_dir, model,
                                                    use_cache=not args.no_cache, limit=args.limit)

    out = run_dir / "events_llm.json"
    out.write_text(events_file.model_dump_json(indent=2), encoding="utf-8")
    summary = build_llm_summary(events_file, stats)
    report_path = run_dir / "events_llm_report.txt"
    report_path.write_text("\n".join(summary + [""] + report), encoding="utf-8")

    print("\nDone! All events are valid against the schema.")
    for line in summary:
        print("  " + line)
    print(f"  Saved : {out}")
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
