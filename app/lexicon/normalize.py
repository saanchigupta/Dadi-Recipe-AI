"""
Task 4.2: Tag every transcript line with cooking words and quantities.

Example
  Line:  "ek katori doodh aur thora saa cheeni daalo"
  Terms: number "one", unit "katori", ingredient "milk",
         vague amount "a little", ingredient "sugar", action "add"
  Quantities:
    "ek katori"  -> milk, 150 to 200 ml
    "thora saa"  -> sugar, "a small amount" (vague: ask Dadi)

How words are matched (from most to least sure):
  1. exact     : the spelling is in the lexicon            ("gaajar")
  2. spelling  : same word after simplifying the spelling  ("gaaajar", "gajjar")
  3. fuzzy     : very close spelling ("elaichee"). Only for ingredients and
                 actions, only for words of 5+ letters with the same first letter,
                 and ALWAYS flagged needs_review.

Nothing is silently trusted: every term and quantity carries
"needs_review" and "review_reasons" so Task 7 and the UI can show doubt.

It reads   output/<video_id>/transcript.json   (after Task 3.2 and 3.3)
adds       "terms" and "quantities" to every segment
writes     output/<video_id>/lexicon_report.txt (easy to read)
"""

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

from app.audio.quality import LOW_WORD_PROB
from app.lexicon.lexicon import load_lexicon

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

MAX_PHRASE_WORDS = 5      # longest phrase in the lexicon, e.g. "ghee alag ho jaaye"
FUZZY_MIN_SIMILARITY = 0.88
FUZZY_MIN_LENGTH = 5      # never fuzzy-match short words like "aane" or "do"
FUZZY_TYPES = {"ingredient", "action"}   # units/numbers/amounts must match exactly or by spelling

# Small words that may sit between an amount and its ingredient:
#   "ek katori bhar doodh", "do chammach ka ghee"
FILLER_WORDS = {"ka", "ki", "ke", "sa", "si", "se", "bhar", "bar", "hi", "wala", "vala", "of"}


# ---------------------------------------------------------------------------
# 1. Spelling helpers
# ---------------------------------------------------------------------------

def spelling_key(word: str) -> str:
    """
    Simplify a spelling so different Hinglish spellings look the same:
      gaajar -> gajar, cheenee -> chini, doodh -> dudh, jaaye -> jae
    """
    w = word.lower()
    w = w.replace("aa", "a").replace("ee", "i").replace("oo", "u")
    w = w.replace("w", "v").replace("z", "j")
    w = re.sub(r"(?<=[aeiou])y(?=[aeiou])", "", w)  # "jaaye" and "jaae" -> "jae"
    w = re.sub(r"(.)\1+", r"\1", w)  # remove doubled letters: "gajjar" -> "gajar"
    return w


FILLER_KEYS = {spelling_key(w) for w in FILLER_WORDS}  # "kaa", "kee", "saa" count too


def _clean_token(token: str) -> str:
    """Lowercase and strip punctuation, preserving numeric ranges such as 3-4."""
    value = token.lower().strip()
    if re.fullmatch(r"\d+(?:\.\d+)?-\d+(?:\.\d+)?", value):
        return value
    return re.sub(r"[^\w]", "", value)


def _is_filler(token: dict) -> bool:
    """True for small linking words, in any spelling: "kaa" = "ka", "bhar"/"bar"."""
    return spelling_key(token["text"]) in FILLER_KEYS


def build_matchers(lookup: dict) -> dict:
    """Prepare faster lookup tables once: by spelling key and a list for fuzzy matching."""
    by_key = {}
    for spelling, matches in lookup.items():
        key = " ".join(spelling_key(part) for part in spelling.split())
        by_key.setdefault(key, (spelling, matches))
    single_words = [
        s for s, matches in lookup.items()
        if " " not in s and len(s) >= FUZZY_MIN_LENGTH and any(m["type"] in FUZZY_TYPES for m in matches)
    ]
    return {"exact": lookup, "by_key": by_key, "single_words": single_words}


def _find(phrase: str, matchers: dict, allow_fuzzy: bool):
    """Try exact, then spelling, then fuzzy. Return (variant, matches, how) or None."""
    if phrase in matchers["exact"]:
        return phrase, matchers["exact"][phrase], "exact"
    key = " ".join(spelling_key(p) for p in phrase.split())
    if key in matchers["by_key"]:
        variant, matches = matchers["by_key"][key]
        return variant, matches, "spelling"
    if allow_fuzzy and " " not in phrase and len(phrase) >= FUZZY_MIN_LENGTH:
        # only compare with words that start with the same letter ("aane" can never become "daane")
        candidates = [w for w in matchers["single_words"] if w[0] == phrase[0]]
        close = difflib.get_close_matches(phrase, candidates, n=1, cutoff=FUZZY_MIN_SIMILARITY)
        if close:
            matches = [m for m in matchers["exact"][close[0]] if m["type"] in FUZZY_TYPES]
            return close[0], matches, "fuzzy"
    return None


# ---------------------------------------------------------------------------
# 2. Turn a segment into a list of tokens (words with timestamps)
# ---------------------------------------------------------------------------

def segment_tokens(seg: dict) -> list:
    """
    Use the word list from Whisper so every token keeps its own time and
    probability. If there are no words, fall back to splitting the text.
    """
    tokens = []
    words = seg.get("words") or []
    if words:
        pieces = [(part, w["start"], w["end"], w.get("probability", 1.0))
                  for w in words for part in w.get("word_roman", w["word"]).split()]
    else:
        pieces = [(part, seg["start"], seg["end"], None)
                  for part in seg.get("text_roman", seg.get("text", "")).split()]
    # Whisper may split a spoken numeric range across word records, e.g.
    # ["3-", "4"] or ["3", "-", "4"]. Rejoin only when the source
    # records explicitly contain a hyphen; never merge unrelated numbers.
    merged_pieces = []
    i = 0
    while i < len(pieces):
        raw, start, end, prob = pieces[i]
        raw_text = raw.strip()

        # Form 1: ["3-", "4"] or ["0.5-", "1"]
        if (re.fullmatch(r"\d+(?:\.\d+)?-", raw_text)
                and i + 1 < len(pieces)
                and re.fullmatch(r"\d+(?:\.\d+)?", pieces[i + 1][0].strip())):
            nxt = pieces[i + 1]
            merged_pieces.append((raw_text + nxt[0].strip(), start, nxt[2], prob))
            i += 2
            continue

        # Form 2: ["3", "-", "4"]
        if (re.fullmatch(r"\d+(?:\.\d+)?", raw_text)
                and i + 2 < len(pieces)
                and pieces[i + 1][0].strip() == "-"
                and re.fullmatch(r"\d+(?:\.\d+)?", pieces[i + 2][0].strip())):
            nxt = pieces[i + 2]
            merged_pieces.append((raw_text + "-" + nxt[0].strip(), start, nxt[2], prob))
            i += 3
            continue

        merged_pieces.append((raw, start, end, prob))
        i += 1

    for raw, start, end, prob in merged_pieces:
        clean = _clean_token(raw)
        if clean:
            tokens.append({"text": clean, "start": start, "end": end, "probability": prob,
                           "boundary_after": bool(re.search(r"[,.;:!?\u0964]$", raw))})

    # Sometimes Whisper's word records omit the hyphen even though the
    # segment transcript contains it (word records: ["3", "4"], text: "3-4").
    # Use the segment text as confirmation before joining adjacent numbers.
    source_text = seg.get("text_roman", seg.get("text", ""))
    i = 0
    while i + 1 < len(tokens):
        left, right = tokens[i], tokens[i + 1]
        if (re.fullmatch(r"\d+(?:\.\d+)?", left["text"])
                and re.fullmatch(r"\d+(?:\.\d+)?", right["text"])):
            pattern = rf"(?<![\w.]){re.escape(left['text'])}\s*-\s*{re.escape(right['text'])}(?![\w.])"
            if re.search(pattern, source_text):
                left["text"] = left["text"] + "-" + right["text"]
                left["end"] = right["end"]
                left["boundary_after"] = right["boundary_after"]
                if left["probability"] is None:
                    left["probability"] = right["probability"]
                elif right["probability"] is not None:
                    left["probability"] = min(left["probability"], right["probability"])
                del tokens[i + 1]
                continue
        i += 1
    return tokens


# ---------------------------------------------------------------------------
# 3. Find terms: longest phrase first ("ghee chhod de" beats "ghee")
# ---------------------------------------------------------------------------

def find_terms(tokens: list, matchers: dict) -> list:
    terms = []
    i = 0
    while i < len(tokens):
        found = None
        for size in range(min(MAX_PHRASE_WORDS, len(tokens) - i), 0, -1):
            phrase = " ".join(t["text"] for t in tokens[i:i + size])
            result = _find(phrase, matchers, allow_fuzzy=(size == 1))
            if result:
                found = (size, phrase, result)
                break
        if not found:
            # Numeric ranges (e.g. 3-4, 0.5-1) are single amount expressions.
            # Keep the original phrase intact; do not collapse "3-4" into "34".
            raw_token = tokens[i]["text"]
            range_match = re.fullmatch(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)", raw_token)
            if range_match:
                lo, hi = map(float, range_match.groups())
                if lo <= hi:
                    terms.append({
                        "type": "number_range",
                        "name": raw_token,
                        "heard": raw_token,
                        "variant": raw_token,
                        "match": "numeric_range",
                        "start": tokens[i]["start"],
                        "end": tokens[i]["end"],
                        "word_prob": tokens[i]["probability"],
                        "needs_review": False,
                        "review_reasons": [],
                        "token_index": i,
                        "token_count": 1,
                        "range_min": lo,
                        "range_max": hi,
                    })
            i += 1
            continue

        size, phrase, (variant, matches, how) = found
        chunk = tokens[i:i + size]
        probs = [t["probability"] for t in chunk if t["probability"] is not None]
        min_prob = round(min(probs), 3) if probs else None
        reasons = []
        if how == "fuzzy":
            reasons.append(f"fuzzy match: heard '{phrase}', guessed '{variant}'")
        if any(m.get("uncertain") for m in matches):
            reasons.append(f"known mis-hearing: heard '{phrase}', assumed '{matches[0]['name']}'")
        for m in matches:
            terms.append({
                "type": m["type"],
                "name": m["name"],
                "heard": phrase,                 # what was in the transcript
                "variant": variant,              # which lexicon spelling it matched
                "match": how,                    # exact / spelling / fuzzy
                "start": chunk[0]["start"],
                "end": chunk[-1]["end"],
                "word_prob": min_prob,
                "needs_review": bool(reasons),
                "review_reasons": reasons,
                "token_index": i,
                "token_count": size,
            })
        i += size
    return terms


# ---------------------------------------------------------------------------
# 4. Build quantities and link them to ingredients by word order
# ---------------------------------------------------------------------------

def _range_text(lo: float, hi: float, unit: str) -> str:
    def fmt(x):
        return f"{x:g}" if x >= 10 else f"{round(x, 2):g}"
    return f"{fmt(lo)} {unit}" if lo == hi else f"{fmt(lo)} to {fmt(hi)} {unit}"


def describe_amount(number: float, unit_entry: dict, max_number: float | None = None) -> dict:
    """Multiply the unit's range by the number (or numeric range) and write it for beginners."""
    hi_factor = max_number if max_number is not None else number
    result = {"kind": unit_entry.get("kind")}
    for u in ("ml", "g", "cm"):
        if f"min_{u}" in unit_entry:
            lo, hi = unit_entry[f"min_{u}"] * number, unit_entry[f"max_{u}"] * hi_factor
            result.update({"range_unit": u, "min": round(lo, 2), "max": round(hi, 2)})
            text = _range_text(lo, hi, u)
            if u == "ml" and hi <= 30:  # small amounts are easier in teaspoons
                text += f" (about {_range_text(lo / 5, hi / 5, 'tsp')})"
            result["beginner"] = text if (number != 1 or max_number is not None) else f"{unit_entry['beginner']}, {text}"
            return result
    if max_number is not None and max_number != number:
        result.update({"range_unit": "count", "min": number, "max": max_number})
        result["beginner"] = _range_text(number, max_number, unit_entry.get("beginner", "")).strip()
    else:
        result["beginner"] = f"{number:g} {unit_entry.get('beginner', '')}".strip()
    return result


def link_ingredient(start_idx: int, end_idx: int, tokens: list, terms: list) -> dict:
    """
    Decide which ingredient an amount belongs to, using word order.
    start_idx/end_idx are the token positions of the amount (end is exclusive).

    Rules (Hindi usually says the amount BEFORE the ingredient: "do chammach ghee"):
      1. An ingredient right AFTER the amount (only filler words like "ka", "bhar"
         in between, and no comma/full stop)                    -> link, "after"
      2. Otherwise, if an ingredient comes right BEFORE the amount
         ("kaju badam 2 chamach"), we do NOT assign it, because it is
         uncertain. We only save it as "possible_ingredient" for review.
      3. Otherwise                                              -> NO ingredient.
    A wrong link is worse than no link: no link becomes a question for Dadi.
    """
    ingredients = {t["token_index"]: t for t in terms if t["type"] == "ingredient"}

    # 1. look forward
    i = end_idx
    if i > 0 and tokens[i - 1]["boundary_after"]:
        i = None  # the amount itself ends a phrase
    while i is not None and i < len(tokens):
        if i in ingredients:
            return {"ingredient": ingredients[i]["name"], "possible_ingredient": None, "link": "after",
                    "_ingredient_term": ingredients[i]}
        if not _is_filler(tokens[i]) or tokens[i]["boundary_after"]:
            break
        i += 1

    # 2. look backward
    i = start_idx - 1
    while i >= 0:
        if tokens[i]["boundary_after"]:
            break  # "kaju badam, 2 chamach ..." -> a comma separates them
        owner = next((t for t in ingredients.values()
                      if t["token_index"] <= i < t["token_index"] + t["token_count"]), None)
        if owner:
            return {"ingredient": None, "possible_ingredient": owner["name"], "link": None}
        if not _is_filler(tokens[i]):
            break
        i -= 1

    return {"ingredient": None, "possible_ingredient": None, "link": None}


def build_quantities(terms: list, tokens: list, lex: dict) -> list:
    units = lex["andaaz"]["units"]
    numbers = lex["andaaz"]["numbers"]
    vague = lex["andaaz"]["vague_amounts"]
    quantities = []

    def make(parts, number, unit_name, amount, vague_flag, extra=None):
        start_idx = parts[0]["token_index"]
        end_idx = parts[-1]["token_index"] + parts[-1]["token_count"]
        q = {
            "phrase": " ".join(p["heard"] for p in parts),
            "number": number,
            "unit": unit_name,
            "vague": vague_flag,
            **amount,
            **(extra or {}),
            "start": parts[0]["start"],
            "end": parts[-1]["end"],
        }
        if "ingredient" not in q:
            q.update(link_ingredient(start_idx, end_idx, tokens, terms))
        # collect every reason to doubt this quantity: its own words AND the linked ingredient
        ing_term = q.pop("_ingredient_term", None)
        reasons = [r for p in parts for r in p["review_reasons"]]
        if ing_term is not None and ing_term not in parts:
            reasons += [f"ingredient: {r}" for r in ing_term["review_reasons"]]
        if q["ingredient"] is None:
            maybe = q.get("possible_ingredient")
            reasons.append(f"ingredient not clear (maybe {maybe}?)" if maybe else "ingredient not clear")
        if vague_flag and q.get("needs_question", True):
            reasons.append("vague amount: ask Dadi")
        q["needs_review"] = bool(reasons)
        q["review_reasons"] = reasons
        quantities.append(q)

    used = set()
    for idx, t in enumerate(terms):
        if idx in used:
            continue
        nxt = terms[idx + 1] if idx + 1 < len(terms) else None

        adjacent = (nxt is not None
                    and nxt["token_index"] == t["token_index"] + t["token_count"]
                    and not tokens[t["token_index"] + t["token_count"] - 1]["boundary_after"])

        # Compound Hinglish numbers:
        # "paune do kilo"   = 2 - 0.25 = 1.75 kg
        # "sava do kilo"    = 2 + 0.25 = 2.25 kg
        # "saadhe teen katori" = 3 + 0.5 = 3.5 katori
        if t["type"] == "number" and adjacent and nxt["type"] == "number":
            third = terms[idx + 2] if idx + 2 < len(terms) else None

            third_adjacent = (
                third is not None
                and third["type"] == "unit"
                and third["token_index"] == nxt["token_index"] + nxt["token_count"]
                and not tokens[nxt["token_index"] + nxt["token_count"] - 1]["boundary_after"]
            )

            offsets = {
                "three quarter": -0.25,
                "one and quarter": 0.25,
                "and a half": 0.5,
            }

            if third_adjacent and t["name"] in offsets:
                base_value = numbers[nxt["name"]]["value"]
                compound_value = base_value + offsets[t["name"]]
                unit_entry = units[third["name"]]

                used.update({idx, idx + 1, idx + 2})

                if unit_entry.get("kind") != "time":
                    make(
                        [t, nxt, third],
                        compound_value,
                        third["name"],
                        describe_amount(compound_value, unit_entry),
                        False
                    )
                continue

        if t["type"] == "number_range":

            lo, hi = t["range_min"], t["range_max"]
            # Numeric range followed by a unit (e.g. "2-3 chammach ghee" or "3-4 minute").
            if adjacent and nxt["type"] == "unit":
                unit_entry = units[nxt["name"]]
                used.update({idx, idx + 1})
                if unit_entry.get("kind") == "time":
                    continue  # durations are handled by timing extraction, not ingredient amounts
                make([t, nxt], None, nxt["name"], describe_amount(lo, unit_entry, max_number=hi), False)
                continue

            # A numeric range before an ingredient: "3-4 elaichi" (or via filler words).
            make(
                [t], None, "count",
                {"kind": "count", "range_unit": "count", "min": lo, "max": hi,
                 "beginner": _range_text(lo, hi, "").strip()},
                False,
            )
            used.add(idx)
        elif t["type"] == "number" and adjacent and nxt["type"] == "unit":
            # "aadha kilaas", "2 chamach"; skip time units like "2 minute"
            used.update({idx, idx + 1})
            if units[nxt["name"]].get("kind") == "time":
                continue
            value = numbers[t["name"]]["value"]
            make([t, nxt], value, nxt["name"], describe_amount(value, units[nxt["name"]]), False)
        elif t["type"] == "number" and adjacent and nxt["type"] == "ingredient":
            # "chaar elaichi" = 4 cardamom pods
            value = numbers[t["name"]]["value"]
            make([t, nxt], value, "count", {"kind": "count", "beginner": f"{value:g}"}, False,
                 {"ingredient": nxt["name"], "possible_ingredient": None, "link": "after",
                  "_ingredient_term": nxt})
            used.add(idx)
        elif t["type"] == "unit":
            # a unit with no number: "katori doodh" means 1 katori; skip time units ("minute")
            used.add(idx)
            if units[t["name"]].get("kind") == "time":
                continue
            make([t], 1, t["name"], describe_amount(1, units[t["name"]]), False)
        elif t["type"] == "vague_amount":
            entry = vague[t["name"]]
            make([t], None, None, {"kind": "vague", "beginner": entry["meaning"],
                                   "needs_question": entry.get("needs_question", True)}, True)
            used.add(idx)
        # a number on its own ("do" = two... or "do" = give!) is ignored: too unreliable
    return quantities


# ---------------------------------------------------------------------------
# 5. Run on the whole transcript
# ---------------------------------------------------------------------------

def normalize_transcript(transcript: dict) -> dict:
    lex = load_lexicon()
    matchers = build_matchers(lex["lookup"])
    for seg in transcript["segments"]:
        tokens = segment_tokens(seg)
        terms = find_terms(tokens, matchers)
        # a line Task 3.3 called "suspicious" (repeated / invented) is never trusted
        if seg.get("quality", {}).get("status") == "suspicious":
            for t in terms:
                t["review_reasons"].append("line marked suspicious in quality check")
                t["needs_review"] = True
        seg["quantities"] = build_quantities(terms, tokens, lex)
        for t in terms:  # token positions were only needed for linking
            t.pop("token_index", None)
            t.pop("token_count", None)
        seg["terms"] = terms

    # A small summary for the whole video: which ingredients, and when
    mentions = {}
    for seg in transcript["segments"]:
        for t in seg["terms"]:
            if t["type"] == "ingredient":
                mentions.setdefault(t["name"], []).append({"segment_id": seg["id"], "start": t["start"],
                                                           "heard": t["heard"], "match": t["match"],
                                                           "needs_review": t["needs_review"]})
    transcript["ingredient_mentions"] = mentions
    transcript["normalized"] = True
    return transcript


def write_report(transcript: dict, path: Path) -> None:
    from app.audio.transcribe import format_time

    lines = ["INGREDIENTS MENTIONED   (a ? after a time = needs review)", ""]
    for name, hits in transcript["ingredient_mentions"].items():
        times = ", ".join(format_time(h["start"]) + ("?" if h["needs_review"] else "") for h in hits)
        lines.append(f"  {name:<18} {len(hits)}x  at {times}")
    lines += ["", "LINE BY LINE", ""]
    for seg in transcript["segments"]:
        if not seg["terms"]:
            continue
        lines.append(f"[{format_time(seg['start'])}] {seg.get('text_roman', seg['text'])}")
        for t in seg["terms"]:
            note = "" if t["match"] == "exact" else f"  ({t['match']} match for '{t['variant']}')"
            lines.append(f"    {t['type']:<13} {t['name']:<18} heard '{t['heard']}'{note}")
            if t["needs_review"]:
                lines.append(f"{'':18}REVIEW: {'; '.join(t['review_reasons'])}")
        for q in seg["quantities"]:
            who = q["ingredient"] or "(no ingredient assigned)"
            lines.append(f"    QUANTITY      '{q['phrase']}' -> {who}: {q['beginner']}")
            if q["needs_review"]:
                lines.append(f"{'':18}REVIEW: {'; '.join(q['review_reasons'])}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Tag transcript lines with cooking words and quantities")
    parser.add_argument("video_id", help="Folder name inside output/, e.g. gajar_ka_halwa")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run_dir = Path(args.output_dir) / args.video_id
    json_path = run_dir / "transcript.json"
    if not json_path.exists():
        sys.exit(f"ERROR: {json_path} not found. Run Task 2.2 first.")

    transcript = json.loads(json_path.read_text(encoding="utf-8"))
    if not transcript.get("has_roman_hinglish"):
        sys.exit("ERROR: Roman Hinglish missing. Run Task 3.2 first: python -m app.audio.hinglish " + args.video_id)

    transcript = normalize_transcript(transcript)
    json_path.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path = run_dir / "lexicon_report.txt"
    write_report(transcript, report_path)

    all_terms = [t for s in transcript["segments"] for t in s["terms"]]
    all_q = [q for s in transcript["segments"] for q in s["quantities"]]
    print("Done! Cooking words tagged.")
    print(f"  Terms found        : {len(all_terms)}")
    for kind in ("ingredient", "action", "doneness_cue", "unit", "vague_amount"):
        print(f"    {kind:<15}: {sum(1 for t in all_terms if t['type'] == kind)}")
    print(f"  Quantities found   : {len(all_q)} ({sum(1 for q in all_q if q['vague'])} vague, "
          f"{sum(1 for q in all_q if q['ingredient'] is None)} without ingredient)")
    print(f"  Needs review       : {sum(1 for t in all_terms if t['needs_review'])} terms, "
          f"{sum(1 for q in all_q if q['needs_review'])} quantities")
    print(f"  Ingredients        : {', '.join(transcript['ingredient_mentions']) or 'none'}")
    print(f"  Updated : {json_path}")
    print(f"  Report  : {report_path}")


if __name__ == "__main__":
    main()
