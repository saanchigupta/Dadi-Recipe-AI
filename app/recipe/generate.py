
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from app.events.from_lexicon import (
    MOISTURE_CUE_ENGLISH,
    PREP_ACTIONS,
    detect_moisture_cue,
)
from app.lexicon.lexicon import load_lexicon
from app.schemas.events import EventsFile
from app.schemas.questions import QuestionsFile
from app.schemas.recipe import Recipe, RecipeIngredient, RecipeStep, RecipeTip


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

PROMPT_VERSION = "8-v6"
CONTINUE_GAP_S = 8.0

CONTINUING_TYPES = {"timing", "doneness_cue", "tip", "heat"}
CONTINUING_ACTIONS = {"stir", "cook", "roast", "mix", "cover"}

LEVEL_ORDER = {"low": 0, "medium": 1, "high": 2}


def fmt_time(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def lowest(levels: list) -> str:
    return min(levels, key=lambda l: LEVEL_ORDER[l]) if levels else "low"


# ---------------------------------------------------------------------------
# 1. Ingredients
# ---------------------------------------------------------------------------

def amount_text(q) -> str:
    if q.status == "not_stated":
        return "not stated"

    if q.beginner and q.phrase and q.phrase.lower() not in q.beginner.lower():
        return f"{q.phrase} ({q.beginner})"

    return q.beginner or q.phrase


def is_ingredient_amount(q) -> bool:
    """Return True only for stated ingredient measurements, never durations."""
    if q is None or q.status == "not_stated":
        return False

    # Quantity schemas may expose a semantic kind as well as a display unit.
    # Prefer the semantic field when available; retain unit checks as a fallback.
    kind = (getattr(q, "kind", None) or "").strip().lower()
    if kind in {"time", "duration", "timing"}:
        return False

    unit = (getattr(q, "unit", None) or "").strip().lower()
    time_units = {
        "minute", "minutes", "min", "mins", "minut", "minuts",
        "minat", "mint", "ment", "lent", "second", "seconds",
        "sec", "secs", "hour", "hours", "hr", "hrs", "day", "days",
    }
    return unit not in time_units


def build_ingredients(events: list, lex: dict) -> list:
    table = lex["cooking"]["ingredients"]
    found = {}

    for e in events:
        if not e.ingredient:
            continue
        # Moisture-reduction references ("paani khushk ho jaane tak") are not added ingredients.
        if e.type == "action" and e.action == "cook" and e.ingredient == "water":
            continue

        item = found.setdefault(
            e.ingredient,
            {
                "amounts": [],
                "levels": [],
                "review": False,
                "event_ids": [],
                "first": e.evidence.start,
            },
        )

        if e.id not in item["event_ids"]:
            item["event_ids"].append(e.id)

        item["levels"].append(
            e.confidence.level if e.confidence else "medium"
        )

        item["review"] = item["review"] or e.review.needs_review

        if is_ingredient_amount(e.quantity):
            item["amounts"].append(e.quantity)

    result = []

    for name, item in sorted(
        found.items(),
        key=lambda kv: kv[1]["first"]
    ):
        if item["amounts"]:
            text = " + ".join(
                amount_text(q) for q in item["amounts"]
            )

            if any(q.status == "vague" for q in item["amounts"]):
                text += " (vague: ask Dadi)"
        else:
            text = "not stated: ask Dadi"

        result.append(
            RecipeIngredient(
                name=name,
                hindi=table.get(name, {}).get("hindi"),
                amounts=item["amounts"],
                amount_text=text,
                confidence=lowest(item["levels"]),
                needs_review=item["review"] or not item["amounts"],
                event_ids=item["event_ids"],
                first_time_s=item["first"],
            )
        )

    return result


# ---------------------------------------------------------------------------
# 2. Steps: group events
# ---------------------------------------------------------------------------

def only_continues(group: list) -> bool:
    """True if a line only continues the previous step."""
    for e in group:
        if e.type == "add_ingredient":
            return False

        if e.type == "action" and (
            e.action not in CONTINUING_ACTIONS or e.ingredient
        ):
            return False

        if e.type not in CONTINUING_TYPES | {"action"}:
            return False

    return True


def group_steps(events: list) -> list:
    by_segment = []
    group_seg_sets = []

    for e in events:
        seg_set = set(e.evidence.segment_ids)
        if by_segment and (group_seg_sets[-1] & seg_set):
            by_segment[-1].append(e)
            group_seg_sets[-1] |= seg_set
        else:
            by_segment.append([e])
            group_seg_sets.append(set(seg_set))

    steps = []

    for group in by_segment:
        if (
            steps
            and only_continues(group)
            and group[0].evidence.start
            - max(x.evidence.end for x in steps[-1])
            <= CONTINUE_GAP_S
        ):
            steps[-1].extend(group)
        else:
            steps.append(list(group))

    return steps


def step_facts(group: list) -> dict:
    facts = {
        "adds": [],
        "actions": [],
        "heat": None,
        "duration": None,
        "cue": None,
        "cue_original": None,
        "tips": [],
        "ingredients": [],
    }

    for e in group:
        is_cook_water = (
            e.type == "action"
            and e.action == "cook"
            and (e.ingredient or "").strip().lower() == "water"
        )
        if e.ingredient and not is_cook_water and e.ingredient not in facts["ingredients"]:
            facts["ingredients"].append(e.ingredient)

        if e.type == "add_ingredient":
            amount = (
                amount_text(e.quantity)
                if is_ingredient_amount(e.quantity)
                else "not stated"
            )

            facts["adds"].append((e.ingredient, amount))

        elif e.type == "action":
            if (
                e.action in PREP_ACTIONS
                and not e.ingredient
                and any(x.type == "add_ingredient" for x in group)
            ):
                continue

            # "water" is often the thing being reduced/evaporated, not an
            # instruction to cook water on its own. Keep the instruction
            # beginner-friendly without inventing a doneness condition.
            if e.action == "cook" and (e.ingredient or "").strip().lower() == "water":
                label = "cook the mixture"
            else:
                label = (
                    f"{e.action} the {e.ingredient}"
                    if e.ingredient
                    else e.action
                )

            if is_ingredient_amount(e.quantity):
                label += f" ({amount_text(e.quantity)})"

            if label not in facts["actions"]:
                facts["actions"].append(label)

        elif e.type == "heat":
            facts["heat"] = e.heat.level

        elif e.type == "timing":
            d = e.duration

            if (
                d.min_minutes is not None
                and d.min_minutes == d.max_minutes
            ):
                facts["duration"] = f"{d.min_minutes:g} minutes"

            elif d.min_minutes is not None:
                facts["duration"] = (
                    f"{d.min_minutes:g} to "
                    f"{d.max_minutes:g} minutes"
                )

            else:
                facts["duration"] = d.phrase

        elif e.type == "doneness_cue":
            facts["cue"] = e.cue_english or e.cue
            facts["cue_original"] = e.cue

        elif e.type == "tip":
            facts["tips"].append(
                e.tip_english or e.tip_original
            )

    # Recover an explicit moisture-reduction cue from the speaker's evidence
    # if an older events.json missed it during extraction.
    if facts["cue"] is None:
        evidence_text = " ".join(
            (e.evidence.text_roman or e.evidence.text or "")
            for e in group
        )
        moisture_phrase = detect_moisture_cue(evidence_text)
        if moisture_phrase:
            facts["cue"] = MOISTURE_CUE_ENGLISH
            facts["cue_original"] = moisture_phrase

    return facts


# ---------------------------------------------------------------------------
# 3. Template writing
# ---------------------------------------------------------------------------

def template_text(facts: dict) -> tuple:
    parts = []

    if facts["heat"]:
        parts.append(
            {
                "off": "Turn off the flame",
                "low": "Keep the flame low",
                "medium": "Keep the flame medium",
                "high": "Keep the flame high",
            }.get(facts["heat"], "Adjust the flame")
        )

    for name, amount in facts["adds"]:
        parts.append(
            f"Add {name}"
            + ("" if amount == "not stated" else f" ({amount})")
        )

    for action in facts["actions"]:
        parts.append(action[0].upper() + action[1:])

    sentence = ". ".join(parts) if parts else "Continue cooking"

    if facts["duration"]:
        sentence += f" for {facts['duration']}"

    if facts["cue"] and facts["cue"] != facts["cue_original"]:
        sentence += f", {facts['cue']}"

    elif facts["cue"]:
        sentence += f" (Dadi's sign: '{facts['cue']}')"

    title = (
        f"Add {facts['adds'][0][0]}"
        if facts["adds"]
        else facts["actions"][0].split(" (")[0].capitalize()
        if facts["actions"]
        else "Heat"
        if facts["heat"]
        else "Continue"
    )

    return title, sentence + "."


# ---------------------------------------------------------------------------
# 4. LLM writing and validation
# ---------------------------------------------------------------------------

class LLMStepText(BaseModel):
    title: str = Field(
        ...,
        description="2 to 5 word step title"
    )

    instruction: str = Field(
        ...,
        description="1 or 2 short sentences for a beginner cook"
    )


SYSTEM_PROMPT = """You write ONE step of a home recipe for a beginner cook, in clear natural English.
You get FACTS (already checked) and Dadi's original words (for context only).

Rules:
- Use ONLY the facts.
- Do not add ingredients, amounts, times, temperatures or tools.
- Write amounts naturally as given in the facts (do not copy '=' signs or labels like 'amount').
- If an amount is "not stated", do not invent or write an amount.
- Include EVERY fact: ingredients, actions, flame, time and doneness sign.
- Do not copy raw Hinglish sentences from Dadi's words into the English instruction or title.
- Do not invent a doneness cue or add an "until" condition unless it is present in FACTS.
- If an action is to cook the mixture, do not describe water as a separate item to cook.
- Keep it to 1 or 2 short sentences.
- Title: 2 to 5 words in plain English.
"""


def facts_prompt(facts: dict, dadi_words: list) -> str:
    lines = ["FACTS:"]

    for name, amount in facts["adds"]:
        lines.append(f"- add {name}: {amount}")

    for action in facts["actions"]:
        lines.append(f"- action: {action}")

    if facts["heat"]:
        lines.append(f"- flame: {facts['heat']}")

    if facts["duration"]:
        lines.append(f"- time: {facts['duration']}")

    if facts["cue"]:
        lines.append(f"- done when: {facts['cue']}")

    lines.append(
        "Dadi's words: " + " / ".join(dadi_words)
    )

    return "\n".join(lines)


CUE_WORDS = [
    r"\buntil\b",
    r"\bgolden\b",
    r"\bbrown\b",
    r"\bcrisp\w*\b",
    r"\bsoft\w*\b",
    r"\bthick\w*\b",
    r"\bfragrant\b",
    r"\baroma\b",
    r"\bbubbl\w*\b",
]

CUE_STOPWORDS = {
    "until", "when", "becomes", "become", "starts", "start",
    "fully", "through", "excess", "sides", "completely",
}

ACTION_SYNONYMS = {
    "add": ["add", "put", "pour", "includ", "stir", "mix"],
    "mix": ["mix", "combin", "stir", "fold"],
    "stir": ["stir", "mix"],
    "roast": ["roast", "toast", "saut", "brown"],
    "fry": ["fry", "saut"],
    "cook": ["cook", "simmer", "boil", "reduc"],
    "boil": ["boil", "simmer"],
    "wash": ["wash", "rins", "clean"],
    "peel": ["peel", "skin"],
    "chop": ["chop", "cut", "slic", "dice"],
    "grate": ["grate", "shred"],
    "cover": ["cover", "lid"],
    "garnish": ["garnish", "top", "sprinkl"],
    "cool": ["cool"],
    "soak": ["soak", "steep"],
    "heat": ["heat", "warm"],
}

HEAT_WORDS = {
    "off": ["off"],
    "low": ["low", "simmer"],
    "medium": ["medium"],
    "high": ["high"],
}


def _has_raw_hinglish_echo(lower_text: str, facts_only_lower: str, dadi_words: list | None) -> bool:
    """Detect when the LLM copied a multi-word Hinglish phrase from Dadi's lines instead of writing English."""
    if not dadi_words:
        return False
    text_words = re.findall(r"[a-z0-9]+", lower_text)
    if len(text_words) < 4:
        return False
    text_joined = " ".join(text_words)
    for line in dadi_words:
        line_words = re.findall(r"[a-z0-9]+", line.lower())
        for i in range(len(line_words) - 3):
            chunk = " ".join(line_words[i:i + 4])
            if chunk in text_joined and chunk not in facts_only_lower:
                return True
    return False


def check_llm_text(
    text: str,
    facts: dict,
    prompt: str,
    lex: dict,
    dadi_words: list | None = None,
) -> str | None:

    if not text or not text.strip():
        return "empty text"

    lower = text.lower()
    if "=" in text or re.search(r"\bamount\s+\w+", lower):
        return "contains raw prompt formatting"

    facts_only_lower = prompt.split("Dadi's words:")[0].lower()
    if _has_raw_hinglish_echo(lower, facts_only_lower, dadi_words):
        return "echoes raw Hinglish words from transcript"

    # Check that ingredients (both added and acted-on) are not omitted.
    required_ingredients = [name for name, _ in facts["adds"]]
    for name in facts["ingredients"]:
        if name not in required_ingredients:
            # Skip 'water' when action was generalized to 'cook the mixture'
            if name == "water" and "cook the mixture" in facts["actions"]:
                continue
            required_ingredients.append(name)

    for name in required_ingredients:
        if (
            name.lower() not in lower
            and name.rstrip("s").lower() not in lower
        ):
            return f"ingredient '{name}' is missing"

    # Check that actions are not omitted.
    for action in facts["actions"]:
        verb = action.split()[0].lower()
        candidates = ACTION_SYNONYMS.get(verb, [verb[:4]])
        if not any(re.search(rf"\b{re.escape(cand)}", lower) for cand in candidates):
            return f"action '{verb}' is missing"

    # Check heat.
    if facts["heat"] and not any(
        re.search(rf"\b{re.escape(word)}\b", lower)
        for word in HEAT_WORDS.get(facts["heat"], [])
    ):
        return f"flame '{facts['heat']}' is missing"

    # Check duration.
    if facts["duration"]:
        for number in re.findall(
            r"\d+(?:\.\d+)?",
            facts["duration"]
        ):
            if number not in text:
                return f"time '{facts['duration']}' is missing"

    # Check doneness cue.
    if facts["cue"]:
        key_words = [
            word
            for word in re.findall(
                r"[a-z]+",
                facts["cue"].lower()
            )
            if len(word) >= 4 and word not in CUE_STOPWORDS
        ]

        if key_words and not any(
            word[:4] in lower for word in key_words
        ):
            return "the doneness cue is missing"

    else:
        for pattern in CUE_WORDS:
            match = re.search(pattern, lower)
            if match:
                return (
                    f"'{match.group(0)}' suggests a doneness cue "
                    "that Dadi did not give"
                )

    # Check numbers.
    allowed_numbers = set(
        re.findall(r"\d+(?:\.\d+)?", prompt)
    )

    for number in re.findall(r"\d+(?:\.\d+)?", text):
        if number not in allowed_numbers:
            return f"number {number} is not in the facts"

    # Check ingredients not included in this step.
    for name in lex["cooking"]["ingredients"]:
        if name in facts["ingredients"]:
            continue

        if re.search(
            rf"\b{re.escape(name)}s?\b",
            lower
        ):
            if name not in prompt.lower():
                return f"ingredient '{name}' is not in this step"

    return None


def write_step(
    facts: dict,
    dadi_words: list,
    use_llm: bool,
    model: str | None,
    cache: dict,
    lex: dict
) -> tuple:

    template_title, template_instruction = template_text(facts)

    if not use_llm:
        return (
            template_title,
            template_instruction,
            "template",
            None,
        )

    prompt = facts_prompt(facts, dadi_words)

    key = hashlib.sha1(
        "|".join(
            [PROMPT_VERSION, model or "", prompt]
        ).encode("utf-8")
    ).hexdigest()

    try:
        if key not in cache:
            from app.llm.ollama_client import ask_json

            cache[key] = ask_json(
                SYSTEM_PROMPT,
                prompt,
                LLMStepText,
                model=model,
            )

        answer = cache[key]

    except Exception as err:
        return (
            template_title,
            template_instruction,
            "template",
            f"LLM failed ({err})",
        )

    if not answer.get("title", "").strip() or not answer.get("instruction", "").strip():
        return (
            template_title,
            template_instruction,
            "template",
            "LLM text rejected: empty title or instruction",
        )

    problem = check_llm_text(
        answer["title"] + " " + answer["instruction"],
        facts,
        prompt,
        lex,
        dadi_words=dadi_words,
    )

    if problem:
        return (
            template_title,
            template_instruction,
            "template",
            f"LLM text rejected: {problem}",
        )

    return (
        answer["title"].strip(),
        answer["instruction"].strip(),
        "llm",
        None,
    )


# ---------------------------------------------------------------------------
# 5. Build recipe
# ---------------------------------------------------------------------------

def build_recipe(
    run_dir: Path,
    video_id: str,
    use_llm: bool,
    model: str | None
) -> tuple:

    lex = load_lexicon()

    events_file = EventsFile.model_validate_json(
        (run_dir / "events.json").read_text(
            encoding="utf-8"
        )
    )

    events = events_file.events

    if any(e.confidence is None for e in events):
        sys.exit(
            "ERROR: events.json has no confidence yet. "
            "Run Task 7: python -m app.events.confidence "
            + video_id
        )

    if use_llm:
        from app.llm.ollama_client import (
            check_ollama,
            get_model_name,
        )

        model = model or get_model_name()
        check_ollama(model)

    cache_path = run_dir / "recipe_llm_cache.json"

    cache = (
        json.loads(
            cache_path.read_text(encoding="utf-8")
        )
        if cache_path.exists()
        else {}
    )

    notes = []
    steps = []

    for group in group_steps(events):

        if all(e.type == "tip" for e in group):
            continue

        facts = step_facts(group)

        dadi_words = []

        for e in group:
            words = e.evidence.text_roman or e.evidence.text

            if words not in dadi_words:
                dadi_words.append(words)

        title, instruction, written_by, note = write_step(
            facts,
            dadi_words,
            use_llm,
            model,
            cache,
            lex,
        )

        number = len(steps) + 1

        if note:
            notes.append(f"step {number}: {note}")

        reasons = []

        for e in group:
            for reason in e.review.reasons:
                if reason not in reasons:
                    reasons.append(reason)

        segment_ids = []

        for e in group:
            for segment_id in e.evidence.segment_ids:
                if segment_id not in segment_ids:
                    segment_ids.append(segment_id)

        steps.append(
            RecipeStep(
                number=number,
                title=title,
                instruction=instruction,
                written_by=written_by,
                dadi_words=dadi_words,
                ingredients=facts["ingredients"],
                heat=facts["heat"],
                duration=facts["duration"],
                doneness_cue=facts["cue"],
                start_s=min(e.evidence.start for e in group),
                end_s=max(e.evidence.end for e in group),
                confidence=lowest(
                    [e.confidence.level for e in group]
                ),
                needs_review=any(
                    e.review.needs_review for e in group
                ),
                review_reasons=reasons,
                event_ids=[e.id for e in group],
                segment_ids=segment_ids,
            )
        )

    if use_llm:
        cache_path.write_text(
            json.dumps(cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    tips = [
        RecipeTip(
            original=e.tip_original,
            english=e.tip_english,
            time_s=e.evidence.start,
            confidence=e.confidence.level,
            event_id=e.id,
        )
        for e in events
        if e.type == "tip"
    ]

    questions_path = run_dir / "questions_for_dadi.json"

    questions = (
        QuestionsFile.model_validate_json(
            questions_path.read_text(encoding="utf-8")
        ).questions
        if questions_path.exists()
        else []
    )

    recipe = Recipe(
        video_id=video_id,
        title=video_id.replace("_", " ").title(),
        ingredients=build_ingredients(events, lex),
        steps=steps,
        tips=tips,
        questions_for_dadi=questions,
        llm_model=model if use_llm else None,
        created_at=datetime.now().isoformat(timespec="seconds"),
    )

    return recipe, notes


# ---------------------------------------------------------------------------
# 6. Markdown output
# ---------------------------------------------------------------------------

def to_markdown(recipe: Recipe) -> str:
    badge = {
        "high": "",
        "medium": " (medium confidence)",
        "low": " (LOW confidence: check)",
    }

    out = [
        f"# {recipe.title}",
        "",
        f"Servings: {recipe.servings or 'not stated'}",
        "",
        "## Ingredients",
        "",
    ]

    for ingredient in recipe.ingredients:
        hindi = (
            f" ({ingredient.hindi})"
            if ingredient.hindi
            and ingredient.hindi != ingredient.name
            else ""
        )

        out.append(
            f"- **{ingredient.name}**{hindi}: "
            f"{ingredient.amount_text}"
            f"{badge[ingredient.confidence]}"
        )

    out += ["", "## Steps", ""]

    for step in recipe.steps:
        out.append(
            f"{step.number}. **{step.title}** "
            f"[{fmt_time(step.start_s)}]"
            f"{badge[step.confidence]}  "
        )

        out.append(f"   {step.instruction}  ")

        out.append(
            f"   *Dadi: \"{' / '.join(step.dadi_words)}\"*"
        )

    if recipe.tips:
        out += ["", "## Dadi's tips", ""]

        for tip in recipe.tips:
            out.append(
                f"- \"{tip.original}\": "
                f"{tip.english or ''} "
                f"[{fmt_time(tip.time_s)}]"
            )

    if recipe.questions_for_dadi:
        out += ["", "## Questions to ask Dadi", ""]

        for question in recipe.questions_for_dadi:
            out.append(f"- {question.question}")

    return "\n".join(out) + "\n"



def main():
    parser = argparse.ArgumentParser(
        description="Task 8: build recipe.json and recipe.md"
    )

    parser.add_argument(
        "video_id",
        help="Folder name inside output/, e.g. gajar_ka_halwa",
    )

    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
    )

    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Write steps with templates only (no Ollama)",
    )

    parser.add_argument("--model", default=None)

    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(
            encoding="utf-8",
            errors="replace",
        )

    run_dir = Path(args.output_dir) / args.video_id

    if not (run_dir / "events.json").exists():
        sys.exit(
            "ERROR: events.json not found. "
            "Run Task 6 and Task 7 first."
        )

    recipe, notes = build_recipe(
        run_dir,
        args.video_id,
        not args.no_llm,
        args.model,
    )

    (run_dir / "recipe.json").write_text(
        recipe.model_dump_json(indent=2),
        encoding="utf-8",
    )

    (run_dir / "recipe.md").write_text(
        to_markdown(recipe),
        encoding="utf-8",
    )

    by_llm = sum(
        1 for step in recipe.steps
        if step.written_by == "llm"
    )

    without_amount = sum(
        1 for ingredient in recipe.ingredients
        if not ingredient.amounts
    )

    print(f"Done! Recipe: {recipe.title}")
    print(
        f"  Ingredients: {len(recipe.ingredients)} "
        f"({without_amount} without amount)"
    )
    print(
        f"  Steps      : {len(recipe.steps)} "
        f"({by_llm} written by LLM, "
        f"{len(recipe.steps) - by_llm} by template)"
    )
    print(f"  Tips       : {len(recipe.tips)}")
    print(f"  Questions  : {len(recipe.questions_for_dadi)}")

    for note in notes:
        print(f"  note: {note}")

    print()
    print(to_markdown(recipe))

    print(f"Saved: {run_dir / 'recipe.json'}")
    print(f"       {run_dir / 'recipe.md'}")


if __name__ == "__main__":
    main()
