"""
Task 6: Generate the final events.json using the defined schema.

Input  (the best one that exists):
    output/<video_id>/events_llm.json     (Task 5.3: rules + LLM, grounded)
    output/<video_id>/events_rules.json   (Task 5.2: rules only, used as fallback)

What this step does:
  1. Loads the events and checks them against the schema.
  2. Joins REPEATED mentions of the same thing in neighbouring lines, e.g.
       [00:38] "chalaate raho"  and  [00:42] "chalaate raho"  -> one 'stir' event
     Two additions of the same ingredient that BOTH state an amount are kept
     separate (Dadi may add milk twice on purpose).
  3. Sorts by time, gives clean ids evt_0001, evt_0002, ...
  4. Adds file details: creation time, source file, video length, counts.
  5. Validates the result again and saves output/<video_id>/events.json
  6. Exports data/schemas/events.schema.json: the official JSON Schema, so
     Developer B (or any tool, in any language) can check events.json too.

Nothing is invented and no review flag is removed: merged events keep the
evidence (segment ids, times, text) and review reasons of every part.

Run:   python -m app.events.build_events_json gajar_ka_halwa
Check: python -m app.events.build_events_json gajar_ka_halwa --check
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from app.schemas.events import CookingEvent, EventsFile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"
SCHEMA_FILE = PROJECT_ROOT / "data" / "schemas" / "events.schema.json"

LLM_ONLY_REASON = "found only by the LLM, not confirmed by lexicon rules"
MERGE_GAP_S = 10.0   # repeated mentions closer than this (seconds) are joined
MERGEABLE_TYPES = {"add_ingredient", "action", "heat"}


# ---------------------------------------------------------------------------
# 1. Joining repeated mentions
# ---------------------------------------------------------------------------

def same_thing(a: dict, b: dict) -> bool:
    """Do two events describe the same thing?"""
    if a["type"] != b["type"] or a["type"] not in MERGEABLE_TYPES:
        return False
    if a["type"] == "add_ingredient":
        if a["ingredient"] != b["ingredient"]:
            return False
        # both state an amount -> probably two real additions: keep both
        return "not_stated" in (a["quantity"]["status"], b["quantity"]["status"])
    if a["type"] == "action":
        return a["action"] == b["action"] and (a.get("ingredient") or None) == (b.get("ingredient") or None)
    return a["heat"]["level"] == b["heat"]["level"]


def join(a: dict, b: dict) -> dict:
    """Join b into a. Keeps every piece of evidence and every review reason."""
    ea, eb = a["evidence"], b["evidence"]
    new_segs = [s for s in eb["segment_ids"] if s not in ea["segment_ids"]]
    if new_segs:
        ea["segment_ids"] = ea["segment_ids"] + new_segs
        ea["text"] = f"{ea['text']} / {eb['text']}"
        if ea.get("text_roman") and eb.get("text_roman"):
            ea["text_roman"] = f"{ea['text_roman']} / {eb['text_roman']}"
    ea["start"], ea["end"] = min(ea["start"], eb["start"]), max(ea["end"], eb["end"])
    probs = [p for p in (ea.get("min_word_prob"), eb.get("min_word_prob")) if p is not None]
    ea["min_word_prob"] = min(probs) if probs else None
    worst = {"ok": 0, "check": 1, "suspicious": 2}
    statuses = [s for s in (ea.get("asr_status"), eb.get("asr_status")) if s]
    ea["asr_status"] = max(statuses, key=lambda s: worst[s]) if statuses else None

    # keep the stated amount if only one of them has it
    if a["type"] == "add_ingredient" and a["quantity"]["status"] == "not_stated" \
            and b["quantity"]["status"] != "not_stated":
        a["quantity"] = b["quantity"]
    a["found_by"] = sorted(set(a.get("found_by", [])) | set(b.get("found_by", [])))
    ra, rb = a["review"], b["review"]
    for r in rb["reasons"]:
        if r not in ra["reasons"]:
            ra["reasons"].append(r)
    if a["type"] == "add_ingredient" and a["quantity"]["status"] != "not_stated":
        ra["reasons"] = [r for r in ra["reasons"] if r != "quantity not stated"]
    if "rules" in a["found_by"]:
        ra["reasons"] = [r for r in ra["reasons"] if r != LLM_ONLY_REASON]
    ra["sources"] = sorted(set(ra["sources"]) | set(rb["sources"]))
    if "llm" in ra["sources"] and not any(
        "llm" in r.lower() or "not in the lexicon" in r.lower() or "not in the line" in r.lower()
        for r in ra["reasons"]
    ):
        ra["sources"] = [s for s in ra["sources"] if s != "llm"]
    ra["needs_review"] = bool(ra["reasons"])
    return a


def join_repeats(events: list) -> tuple:
    """Walk through events in time order and join repeats in neighbouring lines."""
    result, joined = [], 0
    for e in events:
        partner = None
        for prev in reversed(result):
            if e["evidence"]["start"] - prev["evidence"]["end"] > MERGE_GAP_S:
                continue  # too far back in time
            if prev["evidence"]["segment_ids"] == e["evidence"]["segment_ids"]:
                continue  # same line: Task 5.3 already handled it
            if same_thing(prev, e):
                partner = prev
                break
        if partner is None:
            result.append(e)
        else:
            join(partner, e)
            joined += 1
    return result, joined


# ---------------------------------------------------------------------------
# 2. Build and save events.json
# ---------------------------------------------------------------------------

def load_source(run_dir: Path, preferred_source: str | None = None) -> tuple:
    candidates = (preferred_source,) if preferred_source else ("events_llm.json", "events_rules.json")
    for name in candidates:
        path = run_dir / name
        if path.exists():
            return EventsFile.model_validate_json(path.read_text(encoding="utf-8")), name
    sys.exit("ERROR: no events found. Run Task 5.3 (python -m app.events.from_llm <video_id>) "
             "or Task 5.2 (python -m app.events.from_lexicon <video_id>) first.")


def build_events_json(run_dir: Path, video_id: str, preferred_source: str | None = None) -> tuple:
    source_file, source_name = load_source(run_dir, preferred_source=preferred_source)
    events = [e.model_dump() for e in source_file.events]
    events.sort(key=lambda e: e["evidence"]["start"])     # stable: keeps order inside a line
    events, joined = join_repeats(events)

    for n, e in enumerate(events, start=1):
        e["id"] = f"evt_{n:04d}"

    duration = None
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        duration = json.loads(meta_path.read_text(encoding="utf-8")).get("duration_s")

    final = EventsFile(
        video_id=video_id,
        llm_model=source_file.llm_model,
        asr_model=source_file.asr_model,
        created_at=datetime.now().isoformat(timespec="seconds"),
        source=source_name,
        video_duration_s=duration,
        events=[CookingEvent(**e) for e in events],          # schema check, event by event
    )
    return final, source_name, len(source_file.events), joined


def export_json_schema() -> Path:
    SCHEMA_FILE.parent.mkdir(parents=True, exist_ok=True)
    SCHEMA_FILE.write_text(json.dumps(EventsFile.model_json_schema(), indent=2), encoding="utf-8")
    return SCHEMA_FILE


def check_file(path: Path) -> None:
    """--check: validate an existing events.json and print what is in it."""
    data = EventsFile.model_validate_json(path.read_text(encoding="utf-8"))
    problems = []
    for e in data.events:
        if data.video_duration_s and e.evidence.end > data.video_duration_s + 1:
            problems.append(f"{e.id}: ends at {e.evidence.end}s, after the video ends")
    starts = [e.evidence.start for e in data.events]
    if starts != sorted(starts):
        problems.append("events are not in time order")
    print(f"{path.name} is valid against schema {data.schema_version}: {data.event_count} events, "
          f"{data.needs_review_count} need review.")
    print("  types: " + ", ".join(f"{k} {v}" for k, v in sorted(data.type_counts.items())))
    if problems:
        print("  PROBLEMS:")
        for p in problems:
            print("   - " + p)
        sys.exit(1)
    print("  times: all inside the video and in order.")


def main():
    parser = argparse.ArgumentParser(description="Task 6: build the final events.json")
    parser.add_argument("video_id", help="Folder name inside output/, e.g. gajar_ka_halwa")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--check", action="store_true", help="Only validate an existing events.json")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run_dir = Path(args.output_dir) / args.video_id
    out = run_dir / "events.json"
    if args.check:
        if not out.exists():
            sys.exit(f"ERROR: {out} not found. Build it first (without --check).")
        check_file(out)
        return

    final, source_name, before, joined = build_events_json(run_dir, args.video_id)
    out.write_text(final.model_dump_json(indent=2), encoding="utf-8")
    schema_path = export_json_schema()

    from app.audio.transcribe import format_time
    print(f"Done! events.json built from {source_name}.")
    print(f"  Events in   : {before}")
    print(f"  Repeats joined: {joined}")
    print(f"  Events out  : {final.event_count} ({final.needs_review_count} need review)")
    print("  Types       : " + ", ".join(f"{k} {v}" for k, v in sorted(final.type_counts.items())))
    print(f"  Video length: {final.video_duration_s} s" if final.video_duration_s else
          "  Video length: unknown (meta.json not found)")
    print()
    for e in final.events:
        if e.type == "add_ingredient":
            what = f"{e.ingredient} | {e.quantity.status}" + (f": {e.quantity.phrase}" if e.quantity.phrase else "")
        elif e.type == "action":
            what = f"{e.action} {e.ingredient or ''}".strip()
        elif e.type == "heat":
            what = e.heat.level
        elif e.type == "timing":
            what = e.duration.phrase
        elif e.type == "doneness_cue":
            what = e.cue
        else:
            what = e.tip_english or e.tip_original
        segs = f" (lines {', '.join(e.evidence.segment_ids)})" if len(e.evidence.segment_ids) > 1 else ""
        print(f"  {e.id} [{format_time(e.evidence.start)}] {e.type:<15} {what}{segs}"
              f"{'  REVIEW' if e.review.needs_review else ''}")
    print(f"\n  Saved : {out}")
    print(f"  Schema: {schema_path}")


if __name__ == "__main__":
    main()
