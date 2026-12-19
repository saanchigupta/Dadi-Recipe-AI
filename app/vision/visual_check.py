"""
Task 10.4 (Developer B): Look at the chosen frames -> vision.json

For every window in frames.json we ask the vision model ONE targeted
question that includes what Dadi said, e.g.
    Dadi says: "do chammach ghee daalo". She is adding ghee (do chammach).
    Do the frames show something being added ... could it be ghee?
Targeted questions are faster and invent far fewer ingredients than
"describe this picture".

The model answers agrees = yes / no / unclear. Then OUR CODE applies
safety rules (the model never has the last word):
  * "yes" for an ingredient, but no visible food listed     -> unclear
  * "yes", but the description says it cannot see the thing -> unclear
  * silent-gap windows have no speech to agree with          -> unclear
    (their visible_items are kept, to flag possible unspoken ingredients)
  * the model fails or breaks the format                     -> unclear, error saved

Progress is saved after every window, so you can stop with Ctrl+C and run
again: finished windows are skipped (use --redo to check them again).

Reads:   output/<video_id>/frames.json, events.json
Writes:  output/<video_id>/vision.json

Run:     python -m app.vision.visual_check <video_id> --limit 2     (quick test)
         python -m app.vision.visual_check <video_id>               (all windows)
"""

import argparse
import re
import sys
from datetime import datetime, timezone

from app.audio.transcribe import format_time
from app.llm.ollama_client import check_ollama
from app.schemas.events import CookingEvent, EventsFile
from app.schemas.vision import FramesFile, FrameWindow, VisionCheck, VisionFile
from app.vision.frames import run_dir
from app.vision.select_frames import load_json
from app.vision.vlm import ask_frames, get_vision_model

CANNOT_SEE = re.compile(r"\b(not visible|cannot see|can't see|can not see|unable to see|"
                        r"not clear|unclear|no (?:food|ingredient|pan|pot) (?:is )?visible)\b", re.I)


# ---------------------------------------------------------------- questions
def dadi_words(e: CookingEvent) -> str:
    return (e.evidence.text_roman or e.evidence.text).strip()


def build_question(window: FrameWindow, e: CookingEvent | None) -> str:
    """One targeted question per event type. Uses only fields from events.json, so any recipe works."""
    if window.kind == "gap" or e is None:
        return ("Nobody is speaking at this moment. What is the cook doing? Is any ingredient being "
                "added, or is food being stirred or cooked? List only food items you can clearly see. "
                "agrees: answer \"unclear\" (there is no speech to compare with).")
    said = f'Dadi says: "{dadi_words(e)}".'
    if e.type == "add_ingredient":
        qty = f" ({e.quantity.phrase})" if e.quantity and e.quantity.phrase else ""
        return (f"{said} She is adding {e.ingredient}{qty}. Do the frames show something being added to a "
                f"pan, pot or bowl, and could it be {e.ingredient}? Describe its colour and form "
                f"(powder, seeds, liquid, pieces). agrees = yes only if you can see it being added.")
    if e.type == "doneness_cue":
        sign = e.cue_english or e.cue
        return (f'{said} Her sign that this step is done: "{sign}". Does the food in the frames look like '
                f"that? Describe its colour and texture.")
    if e.type == "heat":
        level = e.heat.level if e.heat else "unknown"
        return (f"{said} The heat should be: {level}. Is a stove flame or burner visible, and does it look "
                f"{level}? If no flame or burner is visible, agrees = unclear.")
    # action (and any future visual type)
    action = e.action or "the action Dadi describes"
    return f"{said} The action is: {action}. Do the frames show this action happening?"


# ---------------------------------------------------------------- safety rules
def apply_rules(window: FrameWindow, answer: dict) -> tuple[str, str | None]:
    """Return (final agrees, note). Our code, not the model, decides the final value."""
    agrees = answer["agrees"]
    if window.kind == "gap":
        return "unclear", ("silent gap: nothing spoken to compare with" if agrees != "unclear" else None)
    if agrees == "yes" and CANNOT_SEE.search(answer["seen"]):
        return "unclear", "model said yes but its description says it cannot see it"
    if agrees == "yes" and window.event_type == "add_ingredient" and not answer["visible_items"]:
        return "unclear", "model said yes but listed no visible food"
    return agrees, None


def check_window(window: FrameWindow, event: CookingEvent | None, model: str) -> VisionCheck:
    question = build_question(window, event)
    base = dict(window_id=window.window_id, kind=window.kind, event_id=window.event_id,
                event_type=window.event_type, start=window.start, end=window.end,
                frame_ids=[f.frame_id for f in window.frames], question=question, model=model)
    try:
        answer = ask_frames([f.path for f in window.frames], question, model=model)
    except Exception as err:
        return VisionCheck(**base, seen="", agrees="unclear", error=str(err)[:300])
    final, note = apply_rules(window, answer)
    return VisionCheck(**base, seen=answer["seen"], agrees=final, model_agrees=answer["agrees"],
                       visible_items=answer["visible_items"], rule_note=note, seconds=answer["seconds"])


# ---------------------------------------------------------------- run
def load_previous(video_id: str, model: str) -> dict[str, VisionCheck]:
    path = run_dir(video_id) / "vision.json"
    if not path.exists():
        return {}
    old = VisionFile.model_validate_json(path.read_text(encoding="utf-8"))
    if old.vision_model != model:
        print(f"vision.json was made with '{old.vision_model}', now using '{model}': starting fresh.")
        return {}
    return {c.window_id: c for c in old.checks if not c.error}


def save(video_id: str, model: str, checks: dict[str, VisionCheck], order: list[str]) -> VisionFile:
    vf = VisionFile(video_id=video_id, vision_model=model,
                    created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    checks=[checks[w] for w in order if w in checks])
    (run_dir(video_id) / "vision.json").write_text(vf.model_dump_json(indent=2), encoding="utf-8")
    return vf


def run(video_id: str, limit: int | None = None, only: str | None = None,
        redo: bool = False, model: str | None = None) -> VisionFile:
    model = model or get_vision_model()
    frames_file = FramesFile.model_validate_json((run_dir(video_id) / "frames.json").read_text(encoding="utf-8"))
    events = {e.id: e for e in EventsFile(**load_json(video_id, "events.json")).events}
    order = [w.window_id for w in frames_file.windows]
    checks = {} if redo else load_previous(video_id, model)

    todo = [w for w in frames_file.windows if w.window_id not in checks]
    if only:
        todo = [w for w in frames_file.windows if w.window_id == only or w.event_id == only]
    if limit:
        todo = todo[:limit]
    print(f"{len(checks)} window(s) already done, checking {len(todo)} now with '{model}'.")
    if todo:
        check_ollama(model)
    for i, w in enumerate(todo, 1):
        c = check_window(w, events.get(w.event_id), model)
        checks[w.window_id] = c
        save(video_id, model, checks, order)          # save after every window
        label = w.event_type or "silent gap"
        changed = f"  [model said {c.model_agrees}: {c.rule_note}]" if c.rule_note else ""
        print(f"[{i}/{len(todo)}] {w.window_id:<16} [{format_time(w.start)}] {label:<15} -> "
              f"{c.agrees.upper():<8} {c.seconds:>5} s  {c.error or c.seen[:70]}{changed}")
    return save(video_id, model, checks, order)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Ask the vision model about each frame window -> vision.json")
    p.add_argument("video_id")
    p.add_argument("--limit", type=int, help="check only the first N windows still to do")
    p.add_argument("--only", help="check one window id or event id, e.g. evt_0012")
    p.add_argument("--redo", action="store_true", help="ignore earlier results and check again")
    p.add_argument("--model")
    a = p.parse_args()
    vf = run(a.video_id, a.limit, a.only, a.redo, a.model)
    print(f"\nResult: {vf.counts}   checks: {vf.check_count}   model time: {vf.total_seconds} s")
    print(f"Saved: {run_dir(a.video_id) / 'vision.json'}")


if __name__ == "__main__":
    main()
