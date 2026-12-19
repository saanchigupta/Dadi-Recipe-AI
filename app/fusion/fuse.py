"""
Task 11 step B (Module 8): Fuse audio + vision + validator evidence -> evidence.json

For every event in events.json we start from its Task 7 audio confidence and
apply these RULES IN CODE (never the model's own opinion), writing every
change into fused.reasons so the UI can explain it:

  vision "yes"        +0.10   the video shows what Dadi said        -> supported
  vision "no"         -0.30   the video shows something different   -> conflict, needs review
  vision "unclear"     0      not visible / not sure                -> no change
  validator confirmed +0.10                                         -> supported
  validator corrected  0      ingredient changed by the agent       -> corrected, needs review
  validator needs_dadi        score capped at 0.79 (never "high")   -> needs_dadi
  unsure word (Whisper probability < 0.5 or 'suspicious' line) and the video
  did NOT agree       score capped at 0.79 (never "high")

Levels use the same limits as Task 7: >= 0.80 high, >= 0.55 medium, below low.

Stale-result guard: if events.json was re-built after vision.json or
validation.json, event ids may point to different events. A vision check is
only used if the event lies inside its window AND the event type matches; a
validator result only if Dadi's words and the type match. Anything else is
ignored and listed in "warnings".

Also: food the camera saw during SILENT stretches that no event mentions is
listed as "unspoken_candidates" (always needs Dadi).

Reads:   output/<video_id>/events.json (Task 6+7), vision.json (Task 10, optional),
         validation.json (Task 9, optional)
Writes:  output/<video_id>/evidence.json, evidence_report.txt
Changes: nothing else.

Run:     python -m app.fusion.fuse <video_id>
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.audio.transcribe import format_time
from app.lexicon.lexicon import load_lexicon
from app.schemas.events import CookingEvent, EventsFile
from app.schemas.evidence import (AudioEvidence, EvidenceFile, EvidenceItem, FusedConfidence,
                                  UnspokenCandidate, ValidatorEvidence, VisionEvidence)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "output"

HIGH_AT, MEDIUM_AT = 0.80, 0.55          # same as Task 7 (app/events/confidence.py)
CAP_NOT_HIGH = 0.79
VISION_YES, VISION_NO, VALIDATOR_CONFIRMED = 0.10, -0.30, 0.10
UNSURE_WORD_PROB = 0.5                   # same as Task 3.3 / Task 9
VISUAL_TYPES = {"add_ingredient", "action", "heat", "doneness_cue"}   # the ones Task 10 looks at


def level_of(score: float) -> str:
    return "high" if score >= HIGH_AT else "medium" if score >= MEDIUM_AT else "low"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def label_of(e: CookingEvent) -> str:
    if e.type == "add_ingredient":
        q = e.quantity
        amount = (q.phrase or q.status.replace("_", " ")) if q else "amount not stated"
        return f"add {e.ingredient} ({amount})"
    if e.type == "action":
        return e.action or "action"
    if e.type == "heat":
        return f"heat: {e.heat.level if e.heat else 'unknown'}"
    if e.type == "timing":
        return f"time: {e.duration.phrase if e.duration and e.duration.phrase else '?'}"
    if e.type == "doneness_cue":
        return f"until: {e.cue_english or e.cue}"
    if e.type == "tip":
        return f"tip: {e.tip_english or e.tip_original}"
    return e.type


# ---------------------------------------------------------------- matching (stale guard)
def vision_for(e: CookingEvent, checks: dict, warnings: list) -> VisionEvidence:
    c = checks.get(e.id)
    if c is None:
        note = None if e.type in VISUAL_TYPES else "speech-only event type: no frames needed"
        return VisionEvidence(status="not_checked", note=note)
    inside = c["start"] - 0.05 <= e.evidence.start <= c["end"] + 0.05     # the event starts inside the window
    if c.get("event_type") != e.type or not inside:
        warnings.append(f"{e.id}: vision result ignored (it belongs to an older events.json; "
                        f"re-run select_frames and visual_check --redo)")
        return VisionEvidence(status="not_checked", note="stale vision result ignored")
    return VisionEvidence(status=c["agrees"], window_id=c["window_id"], frame_ids=c["frame_ids"],
                          seen=c.get("seen") or None, visible_items=c.get("visible_items", []),
                          note=c.get("rule_note") or c.get("error"))


def validator_for(e: CookingEvent, results: dict, warnings: list) -> ValidatorEvidence | None:
    r = results.get(e.id)
    if r is None:
        return None
    if r.get("type") != e.type or r.get("heard") != (e.evidence.text_roman or ""):
        warnings.append(f"{e.id}: validator result ignored (it belongs to an older events.json; "
                        f"re-run the validator)")
        return None
    return ValidatorEvidence(verdict=r["verdict"], corrected_ingredient=r.get("corrected_ingredient"),
                             used_vision=r.get("used_vision", False), reason=r.get("reason", ""))


# ---------------------------------------------------------------- the rules
def fuse(e: CookingEvent, vision: VisionEvidence, validator: ValidatorEvidence | None) -> FusedConfidence:
    conf = e.confidence
    score = conf.score
    status = "audio_only"
    reasons = [f"audio (Task 7): {conf.level} {conf.score}"]

    if vision.status == "yes":
        score += VISION_YES
        status = "supported"
        reasons.append(f"video agrees (+{VISION_YES}): {vision.seen or ''}".strip())
    elif vision.status == "no":
        score += VISION_NO
        status = "conflict"
        reasons.append(f"video disagrees ({VISION_NO}): {vision.seen or ''}".strip())
    elif vision.status == "unclear":
        reasons.append("video unclear (no change)")

    if validator is not None:
        if validator.verdict == "confirmed":
            score += VALIDATOR_CONFIRMED
            if status != "conflict":
                status = "supported"
            reasons.append(f"validator confirmed (+{VALIDATOR_CONFIRMED}): {validator.reason}")
        elif validator.verdict == "corrected":
            status = "corrected"
            reasons.append(f"validator corrected the ingredient to '{validator.corrected_ingredient}': "
                           f"{validator.reason}")
        else:
            score = min(score, CAP_NOT_HIGH)
            if status != "conflict":
                status = "needs_dadi"
            reasons.append(f"validator: needs Dadi (capped at {CAP_NOT_HIGH}): {validator.reason}")

    ev = e.evidence
    unsure_word = ((ev.min_word_prob is not None and ev.min_word_prob < UNSURE_WORD_PROB)
                   or ev.asr_status == "suspicious")
    if unsure_word and vision.status != "yes" and score > CAP_NOT_HIGH:
        score = CAP_NOT_HIGH
        reasons.append(f"unsure word in the recording, not confirmed by video (capped at {CAP_NOT_HIGH})")

    score = round(min(1.0, max(0.0, score)), 2)
    level = level_of(score)
    needs_review = (e.review.needs_review or level == "low"
                    or status in ("conflict", "corrected", "needs_dadi"))
    return FusedConfidence(level=level, score=score, status=status, needs_review=needs_review,
                           reasons=reasons)


# ---------------------------------------------------------------- silent stretches
def ingredient_names() -> dict[str, str]:
    """Every lexicon spelling and English name -> English ingredient name."""
    out = {}
    for name, entry in load_lexicon()["cooking"]["ingredients"].items():
        for v in [name] + entry.get("variants", []):
            out[v.lower()] = name
    return out


def unspoken(vision_checks: list, spoken: set[str]) -> list[UnspokenCandidate]:
    names = ingredient_names()
    found = []
    for c in vision_checks:
        if c.get("kind") != "gap" or not c.get("visible_items"):
            continue
        new = []
        for item in c["visible_items"]:
            text = item.lower()
            known = next((n for v, n in names.items() if f" {v} " in f" {text} "), None)
            if known not in spoken:                    # unknown food, or known but never mentioned
                new.append(f"{item} (= {known})" if known and known != text else item)
        if new:
            found.append(UnspokenCandidate(window_id=c["window_id"], start=c["start"], end=c["end"],
                                           frame_ids=c["frame_ids"], items=new, seen=c.get("seen", "")))
    return found


# ---------------------------------------------------------------- run
def build(video_id: str) -> EvidenceFile:
    run_dir = OUTPUT_ROOT / video_id
    events_raw = read_json(run_dir / "events.json")
    if events_raw is None:
        sys.exit(f"ERROR: {run_dir / 'events.json'} not found. Run Tasks 6 and 7 first.")
    events = EventsFile(**events_raw).events
    if any(e.confidence is None for e in events):
        sys.exit(f"ERROR: events.json has no confidence yet. Run Task 7: python -m app.events.confidence {video_id}")

    warnings, inputs = [], {"events": "events.json"}
    vision_raw = read_json(run_dir / "vision.json")
    if vision_raw is None:
        warnings.append("vision.json not found: fused from audio only (run Task 10 to add video evidence)")
        vision_list = []
    else:
        inputs["vision"] = f"vision.json ({vision_raw.get('vision_model')})"
        vision_list = vision_raw.get("checks", [])
    by_event = {c["event_id"]: c for c in vision_list if c.get("kind") == "event" and c.get("event_id")}
    validation_raw = read_json(run_dir / "validation.json")
    results = {}
    if validation_raw is not None:
        inputs["validator"] = "validation.json"
        results = {r["event_id"]: r for r in validation_raw.get("results", [])}

    items = []
    for e in events:
        vision = vision_for(e, by_event, warnings)
        validator = validator_for(e, results, warnings)
        items.append(EvidenceItem(
            event_id=e.id, type=e.type, label=label_of(e), start=e.evidence.start, end=e.evidence.end,
            segment_ids=e.evidence.segment_ids, heard=e.evidence.text_roman or e.evidence.text,
            audio=AudioEvidence(level=e.confidence.level, score=e.confidence.score,
                                reasons=e.confidence.reasons, asr_status=e.evidence.asr_status,
                                min_word_prob=e.evidence.min_word_prob),
            vision=vision, validator=validator, fused=fuse(e, vision, validator)))

    spoken = {e.ingredient for e in events if e.ingredient}
    counts: dict[str, int] = {}
    for it in items:
        counts[it.fused.status] = counts.get(it.fused.status, 0) + 1
    return EvidenceFile(video_id=video_id, created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        inputs=inputs, warnings=warnings, counts=counts, items=items,
                        unspoken_candidates=unspoken(vision_list, spoken))


def write_report(ef: EvidenceFile, path: Path) -> None:
    lines = [f"EVIDENCE REPORT: {ef.video_id}", f"inputs: {', '.join(ef.inputs.values())}",
             f"status: {ef.counts}", ""]
    lines += [f"WARNING: {w}" for w in ef.warnings] + ([""] if ef.warnings else [])
    for it in ef.items:
        f = it.fused
        changed = "" if (f.level == it.audio.level) else f"  (audio was {it.audio.level})"
        lines.append(f"{it.event_id} [{format_time(it.start)}] {it.label} -> {f.status.upper()} "
                     f"{f.level} {f.score}{changed}{'  REVIEW' if f.needs_review else ''}")
        lines.append(f"   heard: {it.heard}")
        for r in f.reasons[1:]:
            lines.append(f"   {r}")
    if ef.unspoken_candidates:
        lines.append("\nSEEN BUT NOT SPOKEN (ask Dadi):")
        for u in ef.unspoken_candidates:
            lines.append(f"   [{format_time(u.start)}-{format_time(u.end)}] {', '.join(u.items)}: {u.seen}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Module 8: fuse audio, vision and validator evidence")
    p.add_argument("video_id")
    a = p.parse_args()
    ef = build(a.video_id)
    run_dir = OUTPUT_ROOT / a.video_id
    (run_dir / "evidence.json").write_text(ef.model_dump_json(indent=2), encoding="utf-8")
    write_report(ef, run_dir / "evidence_report.txt")
    raised = sum(1 for it in ef.items if level_of(it.fused.score) != it.audio.level)
    print(f"Inputs: {', '.join(ef.inputs.values())}")
    for w in ef.warnings:
        print(f"WARNING: {w}")
    print(f"Events: {len(ef.items)}   status: {ef.counts}")
    print(f"Level changed by vision/validator: {raised}   needs review: "
          f"{sum(1 for it in ef.items if it.fused.needs_review)}   seen but not spoken: {len(ef.unspoken_candidates)}")
    print(f"Saved: {run_dir / 'evidence.json'}\nSaved: {run_dir / 'evidence_report.txt'}")


if __name__ == "__main__":
    main()
