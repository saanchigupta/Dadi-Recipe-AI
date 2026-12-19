
"""
Task 7: Confidence scoring and uncertainty detection.

PART A:
Calculate confidence scores using evidence-based rules.

PART B:
Generate questions for Dadi when information is uncertain.

Reads:
    output/<video_id>/events.json
    output/<video_id>/transcript.json

Writes:
    output/<video_id>/events.json
    output/<video_id>/questions_for_dadi.json
    output/<video_id>/confidence_report.txt

IMPORTANT:
Run Task 6 before Task 7.
Rebuilding events.json removes confidence scores.
"""

import argparse
import json
import sys
from pathlib import Path

from app.events.from_lexicon import COOKING_ACTIONS, detect_moisture_cue
from app.schemas.events import Confidence, EventsFile
from app.schemas.questions import Question, QuestionsFile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"


# ---------------------------------------------------------------------------
# PART A: CONFIDENCE SCORING
# ---------------------------------------------------------------------------

BASE_SCORE = {
    "rules+llm": 0.95,
    "rules": 0.85,
    "llm": 0.65
}

ASR_PENALTY = {
    "check": 0.10,
    "suspicious": 0.40
}

WORD_PROB_PENALTY = [
    (0.5, 0.20),
    (0.7, 0.10)
]

REASON_PENALTIES = [
    ("known mis-hearing", 0.20, "a known mis-hearing was assumed"),
    ("fuzzy match", 0.15, "word matched only approximately"),
    ("not in the lexicon", 0.20, "ingredient not in our dictionary"),
    ("quantity not stated", 0.15, "amount not stated"),
    ("vague amount", 0.10, "amount is vague"),
    ("did not normalize it", 0.10, "amount could not be converted"),
    ("not in the Andaaz table", 0.10, "amount could not be converted"),
    ("has no reliable ingredient link in Task 4", 0.15,
     "amount could not be reliably linked to this ingredient"),
    ("word order links it to", 0.15,
     "LLM and word order disagreed on ingredient for amount"),
    ("by the LLM, not by word order", 0.15,
     "amount linked by the LLM, not by word order"),
    ("is a time expression, not an ingredient quantity", 0.10,
     "LLM mistook a duration for an ingredient amount (removed)"),
    ("is not in the line: removed", 0.10,
     "the LLM said something not in the line (removed)"),
    ("not spoken in this line", 0.10,
     "the LLM named something not in the line (removed)")
]

HIGH_AT = 0.80
MEDIUM_AT = 0.55

CUE_WINDOW_S = 20.0

UNCONFIRMED_TYPES = {
    "add_ingredient",
    "timing",
    "doneness_cue"
}


def fmt_time(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def score_event(e) -> Confidence:
    """Calculate confidence using rules and evidence."""

    found = "+".join(sorted(e.found_by)) if e.found_by else "rules"
    found = {"llm+rules": "rules+llm"}.get(found, found)

    score = BASE_SCORE.get(found, 0.85)

    reasons = {
        "rules+llm": [
            "found by both the dictionary rules and the LLM"
        ],
        "rules": [
            "found by the dictionary rules only"
        ],
        "llm": [
            "found by the LLM only (not confirmed by rules)"
        ]
    }.get(found, ["unknown extraction source"])

    # ASR status penalty
    status = e.evidence.asr_status

    if status in ASR_PENALTY:
        penalty = ASR_PENALTY[status]
        score -= penalty

        reasons.append(
            f"transcript line marked '{status}' (-{penalty:.2f})"
        )

    # Whisper word probability penalty
    prob = e.evidence.min_word_prob

    if prob is not None:
        for limit, penalty in WORD_PROB_PENALTY:
            if prob < limit:
                score -= penalty
                reasons.append(
                    f"Whisper word probability {prob} (-{penalty:.2f})"
                )
                break

    # Review reason penalties
    joined = " | ".join(e.review.reasons)

    for needle, penalty, label in REASON_PENALTIES:
        if needle in joined:
            score -= penalty
            reasons.append(f"{label} (-{penalty:.2f})")

    score = round(min(max(score, 0.0), 1.0), 2)

    if score >= HIGH_AT:
        level = "high"
    elif score >= MEDIUM_AT:
        level = "medium"
    else:
        level = "low"

    return Confidence(
        level=level,
        score=score,
        reasons=reasons
    )


# ---------------------------------------------------------------------------
# PART B: QUESTION GENERATION
# ---------------------------------------------------------------------------

def describe(e) -> str:
    """Create a readable description of an event."""

    if e.type == "add_ingredient":
        return f"add {e.ingredient}"

    if e.type == "action":
        return f"{e.action} {e.ingredient or ''}".strip()

    if e.type == "heat":
        return f"{e.heat.level} flame"

    if e.type == "timing":
        return f"cook for {e.duration.phrase}"

    if e.type == "doneness_cue":
        return f"'{e.cue}' as the sign it is done"

    return f"tip '{e.tip_original}'"


def find_questions(
    events_file: EventsFile,
    transcript: dict
) -> list:
    """Generate questions for uncertain recipe information."""

    qs = []
    events = events_file.events

    def ask(
        kind,
        priority,
        text,
        e=None,
        time_s=None,
        heard=None,
        segment_ids=None
    ):
        qs.append({
            "kind": kind,
            "priority": priority,
            "question": text,
            "time_s": e.evidence.start if e else time_s,
            "heard": (
                e.evidence.text_roman or e.evidence.text
            ) if e else heard,
            "event_ids": [e.id] if e else [],
            "segment_ids": (
                list(e.evidence.segment_ids)
                if e else (segment_ids or [])
            )
        })

    # Ingredients whose quantity is known somewhere in the transcript.
    amount_known = {
        e.ingredient
        for e in events
        if e.ingredient
        and e.quantity
        and e.quantity.status != "not_stated"
    }

    # -----------------------------------------------------------------------
    # 1. Missing or vague quantities
    # -----------------------------------------------------------------------

    for e in events:
        t = fmt_time(e.evidence.start)
        reasons = " | ".join(e.review.reasons)

        if e.type == "add_ingredient" and e.quantity:

            if (
                e.quantity.status == "not_stated"
                and e.ingredient not in amount_known
            ):
                ask(
                    "missing_amount",
                    "high",
                    f"How much {e.ingredient} do you add at {t}? "
                    "No amount was said.",
                    e
                )

            elif e.quantity.status == "vague":
                ask(
                    "vague_amount",
                    "medium",
                    f"At {t} you said '{e.quantity.phrase}' "
                    f"{e.ingredient}. How much is that, "
                    "in spoons or katori?",
                    e
                )

            elif (
                "did not normalize it" in reasons
                or "not in the Andaaz table" in reasons
            ):
                ask(
                    "vague_amount",
                    "medium",
                    f"At {t}, how much is '{e.quantity.phrase}' "
                    f"of {e.ingredient} in spoons, katori or grams?",
                    e
                )

            if (
                "has no reliable ingredient link in Task 4" in reasons
                or "word order links it to" in reasons
                or "by the LLM, not by word order" in reasons
            ):
                phrase_label = e.quantity.phrase or "that amount"
                ask(
                    "unclear_amount_owner",
                    "medium",
                    f"At {t}, was '{phrase_label}' "
                    f"the amount of {e.ingredient}?",
                    e
                )

        # -------------------------------------------------------------------
        # 2. Uncertain words
        # -------------------------------------------------------------------

        if (
            "known mis-hearing" in reasons
            or "fuzzy match" in reasons
        ):
            heard_reason = next(
                (
                    r for r in e.review.reasons
                    if "mis-hearing" in r or "fuzzy match" in r
                ),
                ""
            )

            ask(
                "unclear_word",
                "high",
                f"At {t}, did you say "
                f"{e.ingredient or e.action}? ({heard_reason})",
                e
            )

        elif (
            e.confidence
            and e.confidence.level == "low"
            and "llm" not in e.found_by
        ):
            ask(
                "unclear_word",
                "medium",
                f"At {t}, the recording is unclear. "
                f"Did you say to {describe(e)}?",
                e
            )

        # -------------------------------------------------------------------
        # 3. LLM-only steps requiring confirmation
        # -------------------------------------------------------------------

        if (
            e.found_by == ["llm"]
            and e.confidence
            and e.confidence.level != "high"
            and (
                e.type in UNCONFIRMED_TYPES
                or e.confidence.level == "low"
            )
        ):
            ask(
                "unconfirmed_step",
                "low",
                f"At {t}, did you mean: {describe(e)}?",
                e
            )

    # -----------------------------------------------------------------------
    # 4. Cooking steps without nearby timing or doneness cues
    # -----------------------------------------------------------------------

    asked_at = set()

    for e in events:
        if (
            e.type == "action"
            and e.action in COOKING_ACTIONS - {"heat", "stir"}
        ):
            near = [
                x for x in events
                if x.type in ("timing", "doneness_cue")
                and abs(
                    x.evidence.start - e.evidence.start
                ) <= CUE_WINDOW_S
            ]

            key = round(e.evidence.start)

            if not near and key not in asked_at:
                asked_at.add(key)

                ask(
                    "missing_time_or_cue",
                    "medium",
                    f"At {fmt_time(e.evidence.start)} "
                    f"you {e.action} {e.ingredient or 'it'}. "
                    "For how long, or until what happens?",
                    e
                )

    # -----------------------------------------------------------------------
    # 5. Amounts without a clear ingredient
    # -----------------------------------------------------------------------

    used_phrases = set()

    for e in events:
        if e.quantity and e.quantity.phrase:
            for segment_id in e.evidence.segment_ids:
                used_phrases.add(
                    (segment_id, e.quantity.phrase)
                )

    for seg in transcript.get("segments", []):
        line_adds = any(
            term.get("type") == "action"
            and term.get("name") in ("add", "mix")
            for term in seg.get("terms", [])
        )

        for q in seg.get("quantities", []):
            # Time expressions describe cooking duration, not ingredient
            # amounts. Do not ask which ingredient they belong to.
            quantity_kind = str(q.get("kind") or "").strip().lower()
            quantity_unit = str(q.get("unit") or "").strip().lower()

            is_time_quantity = (
                quantity_kind in {"time", "duration"}
                or quantity_unit in {
                    "minute", "minutes", "min", "mins",
                    "minut", "minuts", "minat", "mint", "ment", "lent",
                    "second", "seconds", "sec", "secs",
                    "hour", "hours", "hr", "hrs",
                    "day", "days", "din",
                    "ghanta", "ghante", "ghanton"
                }
            )

            if (
                line_adds
                and not is_time_quantity
                and q.get("ingredient") is None
                and (seg["id"], q["phrase"]) not in used_phrases
            ):
                maybe = (
                    f" Maybe {q['possible_ingredient']}?"
                    if q.get("possible_ingredient")
                    else ""
                )

                ask(
                    "unclear_amount_owner",
                    "high",
                    f"At {fmt_time(seg['start'])} "
                    f"you said '{q['phrase']}'. "
                    f"Which ingredient was that for?{maybe}",
                    time_s=seg["start"],
                    heard=seg.get("text_roman"),
                    segment_ids=[seg["id"]]
                )

    # -----------------------------------------------------------------------
    # 6. Ingredients mentioned but never used
    # -----------------------------------------------------------------------

    used = {
        e.ingredient
        for e in events
        if e.ingredient
    }

    seg_by_id = {
        seg["id"]: seg
        for seg in transcript.get("segments", [])
        if "id" in seg
    }

    for name, hits in transcript.get(
        "ingredient_mentions", {}
    ).items():

        if name not in used and hits:
            if name == "water" and all(
                detect_moisture_cue(
                    seg_by_id.get(hit["segment_id"], {}).get("text_roman", "")
                    or seg_by_id.get(hit["segment_id"], {}).get("text", "")
                ) is not None
                for hit in hits
            ):
                continue

            first = hits[0]

            ask(
                "mentioned_not_used",
                "low",
                f"You mentioned {name} at "
                f"{fmt_time(first['start'])} "
                f"('{first['heard']}'). Is it used in the recipe?",
                time_s=first["start"],
                heard=first["heard"],
                segment_ids=[first["segment_id"]]
            )

    # -----------------------------------------------------------------------
    # 7. Merge overlapping questions
    # -----------------------------------------------------------------------

    rank = {
        "high": 0,
        "medium": 1,
        "low": 2
    }

    event_by_id = {
        e.id: e for e in events
    }

    merged = []
    consumed = set()

    def get_ingredients(question):
        names = set()

        for event_id in question["event_ids"]:
            event = event_by_id.get(event_id)

            if event and event.ingredient:
                names.add(event.ingredient.lower())

        return names

    for i, q in enumerate(qs):

        if i in consumed:
            continue

        group = [q]
        consumed.add(i)

        ingredients = get_ingredients(q)

        # Merge missing quantity and unclear identity only
        # when the ingredient, timestamp and transcript segment match.
        if q["kind"] in ("missing_amount", "unclear_word"):

            for j, other in enumerate(qs):

                if j in consumed:
                    continue

                if other["kind"] not in (
                    "missing_amount",
                    "unclear_word"
                ):
                    continue

                same_time = (
                    q["time_s"] is not None
                    and other["time_s"] is not None
                    and abs(other["time_s"] - q["time_s"]) <= 0.5
                )

                same_segment = bool(
                    set(q["segment_ids"])
                    & set(other["segment_ids"])
                )

                other_ingredients = get_ingredients(other)

                same_ingredient = bool(
                    ingredients & other_ingredients
                )

                if (
                    same_time
                    and same_segment
                    and same_ingredient
                ):
                    group.append(other)
                    consumed.add(j)

        # Keep the most important priority within this group.
        priority = min(
            (item["priority"] for item in group),
            key=lambda p: rank[p]
        )

        event_ids = list(dict.fromkeys(
            event_id
            for item in group
            for event_id in item["event_ids"]
        ))

        segment_ids = list(dict.fromkeys(
            segment_id
            for item in group
            for segment_id in item["segment_ids"]
        ))

        kinds = {
            item["kind"] for item in group
        }

        # Create a combined question only when appropriate.
        if len(group) > 1 and ingredients:
            ingredient = sorted(ingredients)[0]

            question_text = (
                f"At {fmt_time(q['time_s'])}, "
                f"did you mean {ingredient}?"
            )

            if "missing_amount" in kinds:
                question_text += (
                    " If yes, how much should be added?"
                )

        else:
            question_text = q["question"]

        merged.append({
            **q,
            "question": question_text,
            "event_ids": event_ids,
            "segment_ids": segment_ids,
            "priority": priority
        })

    merged.sort(
        key=lambda item: (
            item["time_s"] or 0,
            rank[item["priority"]]
        )
    )

    return [
        Question(
            id=f"q_{n:03d}",
            **item
        )
        for n, item in enumerate(merged, start=1)
    ]


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def run_confidence(run_dir: Path, video_id: str) -> tuple[EventsFile, QuestionsFile, list[str], list[str], list[str]]:
    """Score events, generate questions for Dadi, and save events/questions/report files."""
    events_path = run_dir / "events.json"

    if not events_path.exists():
        sys.exit(
            "ERROR: events.json not found. Run Task 6 first: "
            "python -m app.events.build_events_json "
            + video_id
        )

    events_file = EventsFile.model_validate_json(
        events_path.read_text(encoding="utf-8")
    )

    transcript_path = run_dir / "transcript.json"

    transcript = (
        json.loads(
            transcript_path.read_text(encoding="utf-8")
        )
        if transcript_path.exists()
        else {}
    )

    # Part A: calculate confidence for every event.
    for e in events_file.events:
        e.confidence = score_event(e)

    events_file = EventsFile.model_validate(
        events_file.model_dump()
    )

    events_path.write_text(
        events_file.model_dump_json(indent=2),
        encoding="utf-8"
    )

    # Part B: generate questions for Dadi.
    questions = QuestionsFile(
        video_id=video_id,
        questions=find_questions(events_file, transcript)
    )

    questions.question_count = len(questions.questions)

    q_path = run_dir / "questions_for_dadi.json"

    q_path.write_text(
        questions.model_dump_json(indent=2),
        encoding="utf-8"
    )

    levels = {"high": 0, "medium": 0, "low": 0}
    lines = []

    for e in events_file.events:
        c = e.confidence
        levels[c.level] += 1
        lines.append(
            f"{e.id} [{fmt_time(e.evidence.start)}] "
            f"{c.level.upper():<6} {c.score:.2f}  "
            f"{e.type:<15} {describe(e)}"
        )
        for reason in c.reasons[1:]:
            lines.append(f"{'':34}- {reason}")

    q_lines = [
        f"{q.id} [{fmt_time(q.time_s or 0)}] "
        f"({q.priority}) {q.question}"
        for q in questions.questions
    ]

    summary = [
        f"Events: {events_file.event_count} | "
        f"high {levels['high']} | "
        f"medium {levels['medium']} | "
        f"low {levels['low']}",
        f"Questions for Dadi: {questions.question_count}"
    ]

    report = run_dir / "confidence_report.txt"
    report.write_text(
        "\n".join(
            summary
            + [""]
            + ["EVENTS"]
            + lines
            + [""]
            + ["QUESTIONS TO ASK DADI"]
            + q_lines
        ),
        encoding="utf-8"
    )

    return events_file, questions, summary, lines, q_lines


def main():
    parser = argparse.ArgumentParser(
        description="Task 7: Confidence scores and questions for Dadi"
    )

    parser.add_argument(
        "video_id",
        help="Folder name inside output/, e.g. gajar_ka_halwa"
    )

    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR)
    )

    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(
            encoding="utf-8",
            errors="replace"
        )

    run_dir = Path(args.output_dir) / args.video_id
    events_path = run_dir / "events.json"
    q_path = run_dir / "questions_for_dadi.json"
    report = run_dir / "confidence_report.txt"

    _, _, summary, lines, q_lines = run_confidence(run_dir, args.video_id)

    # Terminal output.
    print("Done! Confidence added to every event.")

    for s in summary:
        print("  " + s)

    print()

    for line in lines:
        if not line.startswith(" "):
            print("  " + line)

    print("\nQuestions to ask Dadi:")

    for line in q_lines:
        print("  " + line)

    print(f"\n  Updated: {events_path}")
    print(f"  Saved  : {q_path}")
    print(f"  Report : {report}")


if __name__ == "__main__":
    main()
