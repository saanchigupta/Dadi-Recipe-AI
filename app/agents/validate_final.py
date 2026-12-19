"""
Task 11 step D (Module 11): Final validation with the Strands validator agent.

Re-uses Developer A's Task 9 validator WITHOUT editing it: the same system
prompt, the same tools (search_transcript, get_frames, ask_vision), the same
safety rules (apply_guards) and the same output schema (validation.json).

What is new here:
  1. FRESHNESS CHECK first. events.json, vision.json, evidence.json and
     recipe_final.json must belong together (same event ids and words, and
     each file made after the one it was built from). Otherwise we stop and
     say which step to re-run, so verdicts can never land on outdated events.
  2. WHICH EVENTS: every event whose FUSED level (step B) is not "high", plus
     every audio-video conflict.
  3. FEWER MODEL CALLS: the agent is told what vision.json already saw, and
     only gets the video tools when that answer was "unclear", "not checked"
     or "no" for a visual event. Results from an earlier, still valid
     validation.json are re-used (use --redo to check again). Progress is saved
     after every event, so Ctrl+C is safe.
  4. TWO EXTRA SAFETY RULES on top of Task 9's (video may support or
     challenge Dadi's words, never replace them):
       * the video DISAGREED (conflict) and a fresh ask_vision did not answer
         "yes" -> it may not "confirm" from audio alone -> needs_dadi
       * a correction must be HEARD in Dadi's line; the video alone can never
         change an ingredient -> needs_dadi
     Only a "yes" from the video (vision.json or a fresh ask_vision) counts as
     video support for Task 9's rule "an unsure word can only be confirmed by
     vision". An "unclear" answer is not support.
  5. OUTPUTS (nothing earlier is overwritten except Task 9's own validation files):
       validation.json, validation_report.txt   (Task 9 format)
       recipe_validated.json, recipe_validated.md
       questions_for_dadi_final.json             (Task 7's questions_for_dadi.json is kept as is)

Run:
  python -m app.agents.validate_final gajar_ka_halwa --limit 2      (quick test, 2 events)
  python -m app.agents.validate_final gajar_ka_halwa                (all eligible events)
  python -m app.agents.validate_final gajar_ka_halwa --no-vision    (agent without video tools)
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from strands import Agent

from app.agents import data
from app.agents import tools as agent_tools
from app.agents.model import make_model
from app.agents.tools import make_tools, vision_available
from app.agents.validator import SYSTEM_PROMPT, apply_guards, build_prompt, heard_nearby, write_report
from app.audio.transcribe import format_time
from app.fusion.fuse import VISUAL_TYPES, fuse, level_of
from app.llm.ollama_client import get_model_name
from app.recipe.finalize import to_markdown
from app.schemas.events import CookingEvent, EventsFile
from app.schemas.evidence import EvidenceFile, ValidatorEvidence
from app.schemas.final_recipe import FinalQuestion, FinalRecipe
from app.schemas.validated_recipe import EventVerdict, FinalQuestionsFile, ValidatedRecipe
from app.schemas.validation import AgentVerdict, ValidationFile, ValidationResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "output"
LEVEL_ORDER = {"low": 0, "medium": 1, "high": 2}
RESOLVED_BY_CONFIRM = {"unclear_word", "unconfirmed_step", "video_conflict"}

VIDEO_HINT = """
VIDEO CHECK ALREADY DONE (vision.json): {status}{seen}
FUSED CONFIDENCE (audio + video): {level} {score}
Rules for the video: it can SUPPORT or CHALLENGE Dadi's words, never replace them.
{tool_hint}"""


# ---------------------------------------------------------------- 1. freshness
def check_fresh(run_dir: Path, events: dict, evidence: EvidenceFile, final: FinalRecipe) -> list[str]:
    problems = []
    mtime = lambda n: (run_dir / n).stat().st_mtime if (run_dir / n).exists() else None
    order = [("events.json", "evidence.json", "python -m app.fusion.fuse"),
             ("vision.json", "evidence.json", "python -m app.fusion.fuse"),
             ("evidence.json", "recipe_final.json", "python -m app.recipe.finalize"),
             ("recipe.json", "recipe_final.json", "python -m app.recipe.finalize")]
    for older, newer, fix in order:
        if mtime(older) and mtime(newer) and mtime(older) > mtime(newer) + 1:
            problems.append(f"{older} is newer than {newer}: re-run  {fix} {run_dir.name}")
    ev_ids = {it.event_id for it in evidence.items}
    if ev_ids != set(events):
        problems.append("evidence.json and events.json have different events: re-run the fuse step")
    for it in evidence.items:
        e = events.get(it.event_id)
        if e and (e.type != it.type or (e.evidence.text_roman or e.evidence.text) != it.heard):
            problems.append(f"{it.event_id}: evidence.json describes a different event: re-run the fuse step")
            break
    used = {eid for i in final.ingredients for eid in i.event_ids} | {eid for s in final.steps for eid in s.event_ids}
    if used - ev_ids:
        problems.append(f"recipe_final.json uses events not in evidence.json {sorted(used - ev_ids)[:5]}: "
                        "re-run  python -m app.recipe.finalize")
    return problems


# ---------------------------------------------------------------- 2+3. one event
def eligible(evidence: EvidenceFile) -> list:
    return [it for it in evidence.items if it.fused.level != "high" or it.fused.status == "conflict"]


def tools_for(item) -> list[str]:
    names = ["search_transcript"]
    if vision_available() and item.type in VISUAL_TYPES and item.vision.status in ("unclear", "not_checked", "no"):
        names += ["get_frames", "ask_vision"]
    return names


def prompt_for(video_id: str, event_raw: dict, item, names: list[str]) -> str:
    v = item.vision
    seen = f": {v.seen}" if v.seen else ""
    if "get_frames" in names:
        start, end = max(0.0, item.start - 2), item.end + 4
        hint = (f"If seeing would help, call get_frames with t_start={start:.1f} and t_end={end:.1f}, "
                f"then ask_vision on ONE frame with a short yes/no question.")
    else:
        hint = "No need to look at the video again."
    return build_prompt(video_id, event_raw) + VIDEO_HINT.format(
        status=v.status, seen=seen, level=item.fused.level, score=item.fused.score, tool_hint=hint)


def validate_one(video_id: str, event_raw: dict, item, model) -> ValidationResult:
    names = tools_for(item)
    tools, log = make_tools(video_id)
    answers: list[str] = []                       # what the vision model answered THIS agent
    real_ask = agent_tools._VISION["ask_vision"]
    if real_ask is not None:                      # wrap (not edit) Task 10's backend to read its answers
        def recording_ask(frame, question):
            a = real_ask(frame, question)
            answers.append(str(a))
            return a
        agent_tools._VISION["ask_vision"] = recording_ask
    agent = Agent(model=model, tools=[tools[n] for n in names], system_prompt=SYSTEM_PROMPT, callback_handler=None)
    start, verdict = time.time(), None
    prompt = prompt_for(video_id, event_raw, item, names)
    for attempt in range(2):                      # same retry as Task 9
        try:
            verdict = agent(prompt, structured_output_model=AgentVerdict).structured_output
            break
        except Exception as err:
            print(f"   ! {item.event_id} attempt {attempt + 1}: {str(err)[:90]}")
            prompt = "Give your final verdict now, in the required format."

    if real_ask is not None:
        agent_tools._VISION["ask_vision"] = real_ask    # put Task 10's backend back as it was

    agent_looked = any(c["tool"] == "ask_vision" for c in log)
    video_said_yes = any(a.strip().lower().startswith("yes") for a in answers)
    # Only a "yes" from the video counts as video support for Task 9's guards.
    # An "unclear" or "no" answer is not support, so it is left out of the log the guards see.
    guard_log = [c for c in log if c["tool"] != "ask_vision"]
    if video_said_yes or item.vision.status == "yes":   # vision.json "yes" also counts
        guard_log.append({"tool": "ask_vision", "args": {"from": "video said yes"}, "times": []})
    final, corrected, note = apply_guards(video_id, event_raw, verdict, guard_log)

    # extra rules: the video may support or challenge, never replace Dadi's words
    if final == "confirmed" and item.fused.status == "conflict" and not video_said_yes:
        why = "a second look did not agree either" if agent_looked else "it was not checked again"
        final, note = "needs_dadi", f"the video disagreed and {why}: cannot confirm from audio alone"
    if final == "corrected" and not heard_nearby(video_id, event_raw, corrected):
        final, corrected, note = "needs_dadi", None, f"'{verdict.corrected_ingredient}' is not heard in Dadi's line: the video cannot replace her words"

    return ValidationResult(
        event_id=item.event_id, type=item.type, time_s=item.start, heard=item.heard,
        before_level=event_raw["confidence"]["level"], before_score=event_raw["confidence"]["score"],
        agent_verdict=verdict.verdict if verdict else None, verdict=final, corrected_ingredient=corrected,
        reason=verdict.reason if verdict else "no answer", guard_note=note,
        tools_used=[c["tool"] for c in log],
        used_vision=(agent_looked or item.vision.status == "yes") and vision_available(),
        open_questions=[], seconds=round(time.time() - start, 1))


# ---------------------------------------------------------------- 5. recipe + questions
def apply_verdicts(final: FinalRecipe, evidence: EvidenceFile, events: dict, results: dict,
                   reused: set, model_name: str) -> tuple[ValidatedRecipe, list[EventVerdict]]:
    items = {it.event_id: it for it in evidence.items}
    new_level, verdicts = {}, []
    for eid, r in results.items():
        it = items[eid]
        val = ValidatorEvidence(verdict=r.verdict, corrected_ingredient=r.corrected_ingredient,
                                used_vision=r.used_vision, reason=r.reason)
        fused = fuse(events[eid], it.vision, val)          # the same step B rules, now with the verdict
        new_level[eid] = fused.level
        verdicts.append(EventVerdict(event_id=eid, label=it.label, verdict=r.verdict,
                                     corrected_ingredient=r.corrected_ingredient, level_before=it.fused.level,
                                     level_after=fused.level, reason=r.reason, guard_note=r.guard_note,
                                     used_vision=r.used_vision, reused=eid in reused))
    level = lambda eid: new_level.get(eid, items[eid].fused.level if eid in items else "low")

    def update(obj, needs_more: bool):
        rs = [results[e] for e in obj.event_ids if e in results]
        if not rs:
            return
        obj.confidence = min((level(e) for e in obj.event_ids), key=lambda x: LEVEL_ORDER[x])
        notes = [f"{r.event_id}: validator {r.verdict}" + (f" ({r.corrected_ingredient})" if r.corrected_ingredient else "")
                 + f": {r.reason}" + (f" [rule: {r.guard_note}]" if r.guard_note else "") for r in rs]
        if any(r.verdict == "needs_dadi" for r in rs):
            obj.status, obj.needs_review = "needs_dadi", True
        elif any(r.verdict == "corrected" for r in rs):
            fix = next(r.corrected_ingredient for r in rs if r.verdict == "corrected")
            obj.status, obj.needs_review = f"corrected: {fix}", True
        else:
            obj.status = "confirmed"
            obj.needs_review = needs_more
            # reasons about doubt for confirmed events are resolved; amount reasons stay
            obj.review_reasons = [x for x in obj.review_reasons if x.startswith("amount:")]
        obj.review_reasons = list(dict.fromkeys(obj.review_reasons + notes))

    vr = ValidatedRecipe(**final.model_dump())
    for ing in vr.ingredients:
        update(ing, any(a.needs_confirmation for a in ing.amounts))
    for s in vr.steps:
        update(s, False)
    vr.validated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    vr.validator_model = model_name
    vr.validation_counts = dict(Counter(v.verdict for v in verdicts))
    vr.event_verdicts = sorted(verdicts, key=lambda v: v.event_id)

    # questions: drop the ones a confirmation answers, add one per unresolved event
    confirmed = {e for e, r in results.items() if r.verdict == "confirmed"}
    kept, resolved = [], 0
    for q in final.questions_for_dadi:
        if q.kind in RESOLVED_BY_CONFIRM and q.event_ids and set(q.event_ids) <= confirmed:
            resolved += 1
            continue
        kept.append(q)
    # an amount question does not cover a doubt about WHAT was added, so only doubt questions count
    covered = {e for q in kept if q.kind in RESOLVED_BY_CONFIRM for e in q.event_ids}
    for eid, r in sorted(results.items()):
        if r.verdict == "confirmed" or eid in covered:
            continue
        it = items[eid]
        what = re.sub(r"\s*\(not stated\)$", "", it.label)
        refused = re.match(r"(?:correction )?'([^']+)'", r.guard_note or "") if r.agent_verdict == "corrected" else None
        if r.verdict == "corrected":
            ask = f"The check suggests '{r.corrected_ingredient}'. Is that right?"
        elif refused:   # the agent wanted to change the ingredient: ask, never replace
            ask = f"The video check wondered if it was '{refused.group(1)}'. Which one did you add?"
        else:
            ask = f"This could not be confirmed ({r.guard_note or r.reason}). Is this what you said and did?"
        text = f"At {format_time(it.start)} you said \"{it.heard}\" ({what}). " + ask
        kept.append(FinalQuestion(id="", source="fusion", kind=f"validator_{r.verdict}",
                                  priority="high" if it.type == "add_ingredient" else "medium",
                                  question=text, time_s=it.start, heard=it.heard, event_ids=[eid]))
    for i, q in enumerate(kept, 1):
        q.id = f"q_{i:03d}"
    vr.questions_for_dadi = kept
    return vr, resolved


def validated_markdown(vr: ValidatedRecipe) -> str:
    out = [to_markdown(vr).rstrip(), "", "## Validation", "",
           f"Checked {len(vr.event_verdicts)} uncertain event(s): " +
           ", ".join(f"{k} {v}" for k, v in vr.validation_counts.items()), ""]
    for v in vr.event_verdicts:
        out.append(f"- {v.event_id} {v.label}: **{v.verdict}**"
                   + (f" ({v.corrected_ingredient})" if v.corrected_ingredient else "")
                   + f", {v.level_before} -> {v.level_after}. {v.reason}"
                   + (f" _Rule: {v.guard_note}_" if v.guard_note else ""))
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- run
def load_inputs(run_dir: Path, video_id: str):
    for name, fix in (("events.json", "Tasks 6-7"), ("evidence.json", "python -m app.fusion.fuse"),
                      ("recipe_final.json", "python -m app.recipe.finalize")):
        if not (run_dir / name).exists():
            sys.exit(f"ERROR: {run_dir / name} not found. Run {fix} {video_id} first.")
    raw = json.loads((run_dir / "events.json").read_text(encoding="utf-8"))
    events = {e.id: e for e in EventsFile(**raw).events}
    events_raw = {e["id"]: e for e in raw["events"]}
    evidence = EvidenceFile.model_validate_json((run_dir / "evidence.json").read_text(encoding="utf-8"))
    final = FinalRecipe.model_validate_json((run_dir / "recipe_final.json").read_text(encoding="utf-8"))
    return events, events_raw, evidence, final


def previous_results(run_dir: Path, events: dict) -> dict:
    path = run_dir / "validation.json"
    if not path.exists():
        return {}
    # Only re-use verdicts made AFTER evidence.json, i.e. by this module with today's rules.
    # An older validation.json (from a plain Task 9 run, which step B read) is checked again.
    if path.stat().st_mtime <= (run_dir / "evidence.json").stat().st_mtime:
        return {}
    old = ValidationFile.model_validate_json(path.read_text(encoding="utf-8"))
    keep = {}
    for r in old.results:
        e: CookingEvent | None = events.get(r.event_id)
        if e and e.type == r.type and (e.evidence.text_roman or "") == r.heard:   # same event, still valid
            keep[r.event_id] = r
    return keep


def save_validation(run_dir: Path, video_id: str, model_name: str, results: dict) -> None:
    rs = [results[k] for k in sorted(results)]
    vf = ValidationFile(video_id=video_id, llm_model=model_name, vision_available=vision_available(),
                        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        checked_count=len(rs), counts=dict(Counter(r.verdict for r in rs)), results=rs)
    (run_dir / "validation.json").write_text(vf.model_dump_json(indent=2), encoding="utf-8")
    write_report(vf, run_dir / "validation_report.txt")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Module 11: final validation -> recipe_validated.json")
    p.add_argument("video_id")
    p.add_argument("--limit", type=int, help="check at most N new events this run")
    p.add_argument("--event", help="check only this event id")
    p.add_argument("--redo", action="store_true", help="ignore earlier validation results")
    p.add_argument("--no-vision", action="store_true", help="do not give the agent the video tools")
    p.add_argument("--model")
    a = p.parse_args()

    vid, run_dir = a.video_id, OUTPUT_ROOT / a.video_id
    events, events_raw, evidence, final = load_inputs(run_dir, vid)
    problems = check_fresh(run_dir, events, evidence, final)
    if problems:
        print("STOPPED: the input files do not belong together:")
        for pr in problems:
            print(f"  - {pr}")
        sys.exit(1)
    print("Freshness check: events.json, vision.json, evidence.json and recipe_final.json belong together.")

    if not a.no_vision:
        from app.vision.backend import enable_vision
        enable_vision()
    model_name = a.model or get_model_name()

    todo = eligible(evidence)
    if a.event:
        todo = [it for it in evidence.items if it.event_id == a.event]
    results = {} if a.redo else {k: r for k, r in previous_results(run_dir, events).items()
                                 if k in {it.event_id for it in todo}}
    reused = set(results)
    new = [it for it in todo if it.event_id not in results]
    if a.limit:
        new = new[:a.limit]
    print(f"Eligible events: {len(todo)} (fused level not high, or conflict)   "
          f"re-used: {len(reused)}   to check now: {len(new)}   (vision {'ON' if vision_available() else 'OFF'})")

    model = make_model(a.model) if new else None
    for i, it in enumerate(new, 1):
        r = validate_one(vid, events_raw[it.event_id], it, model)
        results[it.event_id] = r
        save_validation(run_dir, vid, model_name, results)       # progress is safe after every event
        print(f"[{i}/{len(new)}] {it.event_id} {it.type:<15} {it.fused.level:<6} -> {r.verdict}"
              + (f" ({r.corrected_ingredient})" if r.corrected_ingredient else "")
              + (f"   [model said {r.agent_verdict}]" if r.agent_verdict != r.verdict else "")
              + f"   tools: {', '.join(r.tools_used) or 'none'}   {r.seconds} s")
    if results:
        save_validation(run_dir, vid, model_name, results)

    vr, resolved = apply_verdicts(final, evidence, events, results, reused, model_name)
    (run_dir / "recipe_validated.json").write_text(vr.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "recipe_validated.md").write_text(validated_markdown(vr), encoding="utf-8")
    qf = FinalQuestionsFile(video_id=vid, created_at=vr.validated_at, question_count=len(vr.questions_for_dadi),
                            resolved_count=resolved, questions=vr.questions_for_dadi)
    (run_dir / "questions_for_dadi_final.json").write_text(qf.model_dump_json(indent=2), encoding="utf-8")

    by = {k: [v.event_id for v in vr.event_verdicts if v.verdict == k] for k in ("confirmed", "corrected", "needs_dadi")}
    print(f"\nResult: confirmed {len(by['confirmed'])}, corrected {len(by['corrected'])}, "
          f"needs Dadi {len(by['needs_dadi'])}   (of {len(results)} checked; {len(todo) - len(results)} still to check)")
    for k, ids in by.items():
        if ids:
            print(f"  {k}: {', '.join(ids)}")
    print(f"Questions for Dadi: {qf.question_count} ({resolved} resolved by confirmations)")
    for n in ("validation.json", "validation_report.txt", "recipe_validated.json", "recipe_validated.md",
              "questions_for_dadi_final.json"):
        print(f"Saved: {run_dir / n}")


if __name__ == "__main__":
    main()
