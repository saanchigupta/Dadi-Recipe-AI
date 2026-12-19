"""
Task 11 step C (Modules 9-10): Evidence check + final recipe -> recipe_final.json

Module 9 (the recipe draft) is Task 8: recipe.json, already grounded in event ids.
This file is Module 10, the evidence check, and writes the FINAL recipe:

  1. EVIDENCE CHECK. Every ingredient, step and tip must point to events that
     exist in evidence.json. Items with no surviving evidence are DROPPED and
     listed in "dropped" (this happens when recipe.json is older than events.json).
     Items whose video evidence disagrees are KEPT but flagged for review.
  2. CONFIDENCE. Each item takes the LOWEST fused level of its events
     (audio + video + validator, step B), with the reasons.
  3. AMOUNTS. Dadi's phrase is always kept. We add a beginner text:
       measured  "aadha kilo" -> 500 g                       (precise unit)
       estimate  "do chammach" -> 10 to 30 ml, estimate      (household unit)
       estimate  "thoda sa namak" -> about 1/4 to 1/2 tsp    (ingredient-aware, still ask Dadi)
       to_taste  "swad anusar namak" -> start small and taste
       ambiguous "thoda zyada", "andaaze se" -> kept as said, flagged, no number invented
       not_stated -> "not stated: ask Dadi"
     Estimates come from data/lexicon/andaaz_context.json (ingredient first, then category),
     so "thoda sa namak" and "thoda sa ghee" get different ranges.
  4. CUES AND TECHNIQUES. Doneness cues keep Dadi's words + English + a video
     frame (visual checkpoint). Technique phrases ("achhe se", "thoda-thoda karke")
     found in her words are explained in English.
  5. QUESTIONS. Task 7 questions + new ones from video conflicts, food seen but
     not spoken, and amounts that stay ambiguous.

Reads:   output/<video_id>/recipe.json (Task 8), evidence.json (step B), events.json
Writes:  output/<video_id>/recipe_final.json, recipe_final.md
Changes: nothing else (recipe.json stays as Task 8 made it).

Run:     python -m app.recipe.finalize <video_id>
"""

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.audio.transcribe import format_time
from app.lexicon.lexicon import load_lexicon
from app.lexicon.normalize import spelling_key
from app.schemas.events import EventsFile
from app.schemas.evidence import EvidenceFile
from app.schemas.final_recipe import (Amount, Cue, DroppedItem, FinalIngredient, FinalQuestion, FinalRecipe,
                                      FinalStep, FinalTip, SeenNotSpoken, Technique)
from app.schemas.recipe import Recipe

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "output"
CONTEXT_PATH = PROJECT_ROOT / "data" / "lexicon" / "andaaz_context.json"

LEVEL_ORDER = {"low": 0, "medium": 1, "high": 2}
STATUS_ORDER = {"conflict": 0, "corrected": 1, "needs_dadi": 2, "audio_only": 3, "supported": 4}
NO_ESTIMATE_VAGUE = {"a lot", "a little more", "by estimate", "as needed", "equal amount"}


# ---------------------------------------------------------------- helpers
def words_key(text: str) -> str:
    """'Thoda-thoda karke!' -> spelling keys 'thoda thoda karke' (any spelling)."""
    return " ".join(spelling_key(w) for w in re.findall(r"[a-z]+", text.lower()))


def load_context() -> dict:
    if not CONTEXT_PATH.exists():
        sys.exit(f"ERROR: {CONTEXT_PATH} not found. Copy andaaz_context.json into data/lexicon/.")
    return json.loads(CONTEXT_PATH.read_text(encoding="utf-8"))


def vague_names(lex: dict) -> dict[str, str]:
    """Spelling key of every vague phrase -> its name ('thoda saa' -> 'a little')."""
    out = {}
    for name, entry in lex["andaaz"]["vague_amounts"].items():
        for v in entry.get("variants", []):
            out[words_key(v)] = name
    return out


def worst(levels: list[str]) -> str:
    return min(levels, key=lambda x: LEVEL_ORDER[x]) if levels else "low"


def worst_status(statuses: list[str]) -> str:
    return min(statuses, key=lambda x: STATUS_ORDER.get(x, 0)) if statuses else "audio_only"


def _fmt_range(lo: float, hi: float, unit: str) -> str:
    f = lambda x: f"{x:g}"
    return f"{f(lo)} {unit}" if lo == hi else f"{f(lo)} to {f(hi)} {unit}"


# ---------------------------------------------------------------- amounts
def make_amount(q: dict, ingredient: str, ctx: dict, lex: dict, vague_lookup: dict) -> Amount:
    phrase = q.get("phrase")
    status = q.get("status")
    if status == "not_stated" or (status != "vague" and q.get("min") is None and not phrase):
        return Amount(phrase=phrase, kind="not_stated", text="not stated: ask Dadi",
                      is_estimate=False, needs_confirmation=True)

    if status == "stated":
        unit = q.get("unit")
        precise = unit in ctx["precise_units"]
        text = q.get("beginner") or (_fmt_range(q["min"], q["max"], q["range_unit"]) if q.get("min") is not None else phrase)
        return Amount(phrase=phrase, kind="measured" if precise else "estimate",
                      text=text if precise else f"{text} (estimate)", min=q.get("min"), max=q.get("max"),
                      unit=q.get("range_unit"), is_estimate=not precise,
                      basis=None if precise else f"household measure '{unit}' (sizes differ between kitchens)",
                      needs_confirmation=False)

    # vague: find which vague amount it is, then an ingredient-aware estimate
    vname = vague_lookup.get(words_key(phrase or ""))
    category = lex["cooking"]["ingredients"].get(ingredient or "", {}).get("category")
    table = ctx["vague_estimates"].get(vname or "", {})
    est = table.get("by_ingredient", {}).get(ingredient or "") or table.get("by_category", {}).get(category or "")
    meaning = q.get("beginner") or (vname or "not clear")
    if vname == "to taste":
        tip = est["text"] if est else "add a little, taste, then add more"
        return Amount(phrase=phrase, kind="to_taste", text=f"to taste: {tip}", is_estimate=bool(est),
                      basis="Dadi said 'to taste'", needs_confirmation=False)
    if est and vname not in NO_ESTIMATE_VAGUE:
        return Amount(phrase=phrase, kind="estimate", text=f"{est['text']} (estimate: Dadi said '{phrase}')",
                      min=est.get("min"), max=est.get("max"), unit=est.get("unit"), is_estimate=True,
                      basis=f"'{vname}' for {ingredient} ({'ingredient' if ingredient in table.get('by_ingredient', {}) else category})",
                      needs_confirmation=True)
    return Amount(phrase=phrase, kind="ambiguous", text=f"'{phrase}' = {meaning} (no number: ask Dadi)",
                  is_estimate=False, basis=f"'{vname}' has no safe estimate" if vname else "phrase not in the andaaz table",
                  needs_confirmation=True)


def amount_line(amounts: list[Amount]) -> str:
    if not amounts:
        return "not stated: ask Dadi"
    parts = []
    for a in amounts:
        if a.kind == "not_stated":
            parts.append(a.text)
        elif a.phrase and a.phrase not in a.text:
            parts.append(f"{a.phrase} = {a.text}")
        else:
            parts.append(a.text)
    return "; ".join(dict.fromkeys(parts))


# ---------------------------------------------------------------- techniques
def find_techniques(texts: list[str], ctx: dict) -> list[Technique]:
    joined = f" {words_key(' '.join(texts))} "
    found, used = [], set()
    for name, entry in ctx["techniques"].items():
        for v in sorted(entry["variants"], key=len, reverse=True):     # longest first
            if f" {words_key(v)} " in joined and name not in used:
                found.append(Technique(phrase=v, english=entry["english"]))
                used.add(name)
                break
    return found


# ---------------------------------------------------------------- build
def build(video_id: str) -> FinalRecipe:
    run_dir = OUTPUT_ROOT / video_id
    for name, task in (("recipe.json", "Task 8: python -m app.recipe.generate"),
                       ("evidence.json", "step B: python -m app.fusion.fuse"),
                       ("events.json", "Tasks 6-7")):
        if not (run_dir / name).exists():
            sys.exit(f"ERROR: {run_dir / name} not found. Run {task} {video_id} first.")
    recipe = Recipe.model_validate_json((run_dir / "recipe.json").read_text(encoding="utf-8"))
    evidence = EvidenceFile.model_validate_json((run_dir / "evidence.json").read_text(encoding="utf-8"))
    events = {e.id: e for e in EventsFile(**json.loads((run_dir / "events.json").read_text(encoding="utf-8"))).events}
    ev = {it.event_id: it for it in evidence.items}
    lex, ctx = load_lexicon(), load_context()
    vague_lookup = vague_names(lex)
    dropped, warnings = [], list(evidence.warnings)

    def supported(kind: str, name: str, event_ids: list[str]) -> list:
        items = [ev[e] for e in event_ids if e in ev]
        if not items:
            dropped.append(DroppedItem(kind=kind, name=name, reason=f"none of its events {event_ids} are in "
                                       "evidence.json (recipe.json is older than events.json: re-run Task 8)"))
        elif len(items) < len(event_ids):
            warnings.append(f"{kind} '{name}': events {sorted(set(event_ids) - set(ev))} not in evidence.json")
        return items

    def reasons_of(items) -> list[str]:
        out = []
        for it in items:
            if it.fused.needs_review:
                out += [f"{it.event_id}: {r}" for r in it.fused.reasons[1:]]
        return out

    # ---- ingredients
    ingredients = []
    for ing in recipe.ingredients:
        items = supported("ingredient", ing.name, ing.event_ids)
        if not items:
            continue
        amounts = [make_amount(q.model_dump(), ing.name, ctx, lex, vague_lookup) for q in ing.amounts]
        if not amounts:
            amounts = [Amount(kind="not_stated", text="not stated: ask Dadi", is_estimate=False, needs_confirmation=True)]
        status = worst_status([it.fused.status for it in items])
        reasons = reasons_of(items) + [f"amount: {a.text}" for a in amounts if a.needs_confirmation]
        ingredients.append(FinalIngredient(
            name=ing.name, hindi=ing.hindi, amounts=amounts, amount_text=amount_line(amounts),
            confidence=worst([it.fused.level for it in items]), status=status,
            needs_review=ing.needs_review or any(it.fused.needs_review for it in items) or any(a.needs_confirmation for a in amounts),
            review_reasons=list(dict.fromkeys(reasons)), event_ids=ing.event_ids,
            frame_ids=[f for it in items for f in it.vision.frame_ids], first_time_s=ing.first_time_s))

    # ---- steps
    steps = []
    for s in recipe.steps:
        items = supported("step", f"{s.number}. {s.title}", s.event_ids)
        if not items:
            continue
        cue = None
        cue_items = [it for it in items if it.type == "doneness_cue"]
        if cue_items:
            it = cue_items[0]
            e = events.get(it.event_id)
            frames = it.vision.frame_ids
            fid = frames[len(frames) // 2] if frames else None
            path = run_dir / "frames" / f"{fid}.jpg" if fid else None
            cue = Cue(original=e.cue if e else None, english=(e.cue_english if e and e.cue_english else s.doneness_cue) or "",
                      frame_id=fid, frame_path=path.relative_to(PROJECT_ROOT).as_posix() if path and path.exists() else None,
                      video_check=it.vision.status)
        elif s.doneness_cue:
            cue = Cue(english=s.doneness_cue)
        steps.append(FinalStep(
            number=s.number, title=s.title, instruction=s.instruction, written_by=s.written_by,
            dadi_words=s.dadi_words, ingredients=s.ingredients, heat=s.heat, duration=s.duration, cue=cue,
            techniques=find_techniques(s.dadi_words, ctx), start_s=s.start_s, end_s=s.end_s,
            confidence=worst([it.fused.level for it in items]), status=worst_status([it.fused.status for it in items]),
            needs_review=s.needs_review or any(it.fused.needs_review for it in items),
            review_reasons=list(dict.fromkeys(s.review_reasons + reasons_of(items))),
            event_ids=s.event_ids, segment_ids=s.segment_ids,
            frame_ids=list(dict.fromkeys(f for it in items for f in it.vision.frame_ids))))

    # ---- tips
    tips = []
    for t in recipe.tips:
        items = supported("tip", t.original[:40], [t.event_id])
        if items:
            tips.append(FinalTip(original=t.original, english=t.english, time_s=t.time_s,
                                 confidence=items[0].fused.level, event_id=t.event_id))

    # ---- questions
    questions, seen_keys = [], set()

    def ask(source, kind, priority, text, time_s=None, heard=None, event_ids=()):
        key = (kind, tuple(sorted(event_ids)), text if not event_ids else "")
        if key in seen_keys:
            return
        seen_keys.add(key)
        questions.append(FinalQuestion(id=f"q_{len(questions) + 1:03d}", source=source, kind=kind, priority=priority,
                                       question=text, time_s=time_s, heard=heard, event_ids=list(event_ids)))

    asked_events = set()
    for q in recipe.questions_for_dadi:
        ask("task7", q.kind, q.priority, q.question, q.time_s, q.heard, q.event_ids)
        asked_events |= set(q.event_ids)
    for it in evidence.items:
        if it.fused.status == "conflict":
            ask("fusion", "video_conflict", "high",
                f"At {format_time(it.start)} Dadi says \"{it.heard}\" ({it.label}), but the video seems to show: "
                f"{(it.vision.seen or 'something different').rstrip('. ')}. Which is right?", it.start, it.heard, [it.event_id])
    for ing in ingredients:
        for a in ing.amounts:
            if set(ing.event_ids) & asked_events:
                continue                                   # Task 7 already asks about this ingredient
            if a.kind in ("ambiguous", "estimate") and a.needs_confirmation:
                ask("amount", "vague_amount", "medium", f"How much {ing.name} is '{a.phrase}'?",
                    ing.first_time_s, None, ing.event_ids)
            elif a.kind == "not_stated":
                ask("amount", "missing_amount", "high", f"How much {ing.name} did you add?",
                    ing.first_time_s, None, ing.event_ids)
    seen = [SeenNotSpoken(start=u.start, end=u.end, items=u.items, seen=u.seen, frame_ids=u.frame_ids)
            for u in evidence.unspoken_candidates]
    by_item: dict[str, list] = {}                          # one question per food item, not per window
    for u in seen:
        for item in u.items:
            by_item.setdefault(item, []).append(u)
    for item, windows in by_item.items():
        times = ", ".join(f"{format_time(u.start)}-{format_time(u.end)}" for u in windows[:3])
        more = f" and {len(windows) - 3} more" if len(windows) > 3 else ""
        ask("vision", "seen_not_spoken", "low",
            f"The video shows {item} at {times}{more}, while nothing is said. Was it added there?",
            windows[0].start)

    return FinalRecipe(video_id=video_id, title=recipe.title, servings=recipe.servings,
                       created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       sources={"recipe": "recipe.json (Task 8)", "evidence": "evidence.json (step B)",
                                "estimates": "data/lexicon/andaaz_context.json"},
                       ingredients=ingredients, steps=steps, tips=tips, questions_for_dadi=questions,
                       seen_not_spoken=seen, dropped=dropped, warnings=warnings)


# ---------------------------------------------------------------- markdown
def to_markdown(r: FinalRecipe) -> str:
    badge = {"high": "", "medium": " _(medium confidence)_", "low": " **(low confidence: check)**"}
    out = [f"# {r.title}", "", "Estimates are marked as estimates. Dadi's own words are kept in quotes.", "",
           "## Ingredients", ""]
    for i in r.ingredients:
        hindi = f" ({i.hindi})" if i.hindi and i.hindi != i.name else ""
        out.append(f"- **{i.name}**{hindi}: {i.amount_text}{badge[i.confidence]}")
    out += ["", "## Steps", ""]
    for s in r.steps:
        out.append(f"{s.number}. **{s.title}** [{format_time(s.start_s)}]{badge[s.confidence]}  ")
        out.append(f"   {s.instruction}  ")
        if s.cue:
            said = f"\"{s.cue.original}\" = " if s.cue.original else ""
            out.append(f"   Ready when: {said}{s.cue.english}  ")
        for t in s.techniques:
            out.append(f"   \"{t.phrase}\" = {t.english}  ")
        out.append(f"   *Dadi: \"{' / '.join(s.dadi_words)}\"*")
    if r.tips:
        out += ["", "## Dadi's tips", ""]
        out += [f"- \"{t.original}\": {t.english or ''} [{format_time(t.time_s)}]" for t in r.tips]
    if r.questions_for_dadi:
        out += ["", "## Questions to ask Dadi", ""]
        out += [f"- {q.question}" for q in r.questions_for_dadi]
    return "\n".join(out) + "\n"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Module 10: evidence check -> recipe_final.json")
    p.add_argument("video_id")
    a = p.parse_args()
    r = build(a.video_id)
    run_dir = OUTPUT_ROOT / a.video_id
    (run_dir / "recipe_final.json").write_text(r.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "recipe_final.md").write_text(to_markdown(r), encoding="utf-8")
    kinds: dict[str, int] = {}
    for i in r.ingredients:
        for am in i.amounts:
            kinds[am.kind] = kinds.get(am.kind, 0) + 1
    for w in r.warnings:
        print(f"WARNING: {w}")
    print(f"Ingredients: {len(r.ingredients)}   amounts: {kinds}")
    print(f"Steps: {len(r.steps)}   with a cue: {sum(1 for s in r.steps if s.cue)}   "
          f"with a cue frame: {sum(1 for s in r.steps if s.cue and s.cue.frame_path)}   "
          f"techniques found: {sum(len(s.techniques) for s in r.steps)}")
    print(f"Needs review: {sum(i.needs_review for i in r.ingredients)} ingredient(s), "
          f"{sum(s.needs_review for s in r.steps)} step(s)   questions for Dadi: {len(r.questions_for_dadi)}   "
          f"dropped: {len(r.dropped)}")
    for d in r.dropped:
        print(f"  DROPPED {d.kind} '{d.name}': {d.reason}")
    print(f"Saved: {run_dir / 'recipe_final.json'}\nSaved: {run_dir / 'recipe_final.md'}")


if __name__ == "__main__":
    main()
