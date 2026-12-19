"""
Task 10.3 (Developer B): Choose which video moments to look at -> frames.json

Speech first, vision on demand: the transcript tells us WHEN something
happens, so we only grab pictures around those moments.

  1. EVENT windows: for every visual event in events.json
     (add_ingredient, action, heat, doneness_cue) we take the window
     [event start - 2 s, event end + 4 s] and grab 3 frames in it.
     Tips and timings are speech only, so they get no frames.
  2. GAP windows: long silent stretches (8 s or more with no speech) get a
     couple of frames, because Dadi may add something without saying it.
  3. A frame CAP (default 60) keeps the vision step fast on a laptop CPU.
     When we must drop windows, we keep the most useful ones first:
       ingredients and doneness cues  >  actions  >  heat  >  silent gaps,
     and events that Task 7 rated medium/low get a bonus (they need checking most).

Reads:   output/<video_id>/meta.json, transcript.json, events.json
Writes:  output/<video_id>/frames.json  and  output/<video_id>/frames/*.jpg

Run:     python -m app.vision.select_frames <video_id>
         python -m app.vision.select_frames <video_id> --dry-run     (plan only, no FFmpeg)
"""

import argparse
import json
import sys
from datetime import datetime, timezone

from app.audio.extract_audio import check_ffmpeg_installed
from app.audio.transcribe import format_time
from app.schemas.events import EventsFile
from app.schemas.vision import Frame, FramesFile, FrameWindow
from app.vision.frames import grab_times, load_meta, run_dir, window_times

SETTINGS = {
    "before_s": 2.0,           # look 2 s before Dadi starts speaking
    "after_s": 4.0,            # and 4 s after she stops
    "frames_per_event": 3,
    "gap_min_s": 8.0,          # silence this long gets gap windows
    "gap_step_s": 10.0,        # one gap window per 10 s of silence
    "frames_per_gap": 2,
    "max_gap_windows": 8,
    "max_frames": 60,          # total unique frames for the whole video
}

# Which event types are worth looking at, and how important they are.
TYPE_PRIORITY = {"add_ingredient": 3, "doneness_cue": 3, "action": 2, "heat": 1}
UNSURE_BONUS = 2               # events that are not "high" confidence, or need review
GAP_PRIORITY = 0


def load_json(video_id: str, name: str) -> dict:
    path = run_dir(video_id) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier tasks for '{video_id}' first.")
    return json.loads(path.read_text(encoding="utf-8"))


def event_priority(event) -> int:
    p = TYPE_PRIORITY[event.type]
    unsure = event.review.needs_review or (event.confidence is not None and event.confidence.level != "high")
    return p + (UNSURE_BONUS if unsure else 0)


def event_windows(events_file: EventsFile, duration: float, s: dict) -> list[dict]:
    windows = []
    for e in events_file.events:
        if e.type not in TYPE_PRIORITY:
            continue
        w_start, w_end, times = window_times(e.evidence.start, e.evidence.end, duration,
                                             s["before_s"], s["after_s"], s["frames_per_event"])
        windows.append({"window_id": f"win_{e.id}", "kind": "event", "event_id": e.id,
                        "event_type": e.type, "start": w_start, "end": w_end,
                        "priority": event_priority(e), "times": times})
    return windows


def silent_gaps(segments: list[dict], duration: float, min_gap: float) -> list[tuple[float, float]]:
    """Stretches with no speech, including before the first and after the last line."""
    spans = sorted((float(seg["start"]), float(seg["end"])) for seg in segments)
    gaps, cursor = [], 0.0
    for start, end in spans:
        if start - cursor >= min_gap:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor >= min_gap:
        gaps.append((cursor, duration))
    return gaps


def gap_windows(segments: list[dict], duration: float, s: dict) -> list[dict]:
    windows = []
    for g_start, g_end in silent_gaps(segments, duration, s["gap_min_s"]):
        t = g_start
        while t < g_end and len(windows) < s["max_gap_windows"]:
            piece_end = min(t + s["gap_step_s"], g_end)
            w_start, w_end, times = window_times(t, piece_end, duration, 0.0, 0.0, s["frames_per_gap"])
            windows.append({"window_id": f"win_gap_{len(windows) + 1:03d}", "kind": "gap",
                            "start": w_start, "end": w_end, "priority": GAP_PRIORITY, "times": times})
            t = piece_end
    return windows


def apply_cap(windows: list[dict], max_frames: int) -> tuple[list[dict], list[dict]]:
    """Keep the most important windows until the number of UNIQUE frames reaches max_frames."""
    kept, dropped, used = [], [], set()
    for w in sorted(windows, key=lambda w: (-w["priority"], w["start"])):
        new = set(w["times"]) - used
        if len(used) + len(new) <= max_frames:
            kept.append(w)
            used |= new
        else:
            dropped.append(w)
    return sorted(kept, key=lambda w: (w["start"], w["window_id"])), dropped


def build_frames_file(video_id: str, dry_run: bool = False, settings: dict | None = None) -> FramesFile:
    s = {**SETTINGS, **(settings or {})}
    meta = load_meta(video_id)
    duration = float(meta["duration_s"])
    events_file = EventsFile(**load_json(video_id, "events.json"))
    segments = load_json(video_id, "transcript.json")["segments"]

    windows = event_windows(events_file, duration, s) + gap_windows(segments, duration, s)
    kept, dropped = apply_cap(windows, s["max_frames"])
    skipped = [w["event_id"] for w in dropped if w["kind"] == "event"]

    all_times = sorted({t for w in kept for t in w["times"]})
    if dry_run:
        grabbed = {t: {"frame_id": f"frm_{t:06.1f}", "t": t, "path": "(dry run)"} for t in all_times}
    else:
        check_ffmpeg_installed()
        print(f"Grabbing {len(all_times)} frames with FFmpeg ...")
        grabbed = {f["t"]: f for f in grab_times(video_id, all_times, meta)}

    final = []
    for w in kept:
        frames = [Frame(**grabbed[t]) for t in w["times"] if t in grabbed]
        if not frames:                               # FFmpeg failed for every time in the window
            if w["kind"] == "event":
                skipped.append(w["event_id"])
            continue
        final.append(FrameWindow(frames=frames, **{k: v for k, v in w.items() if k != "times"}))

    return FramesFile(video_id=video_id, video_duration_s=duration, settings=s,
                      created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      skipped_events=sorted(skipped), windows=final)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Choose and grab the video frames to check -> frames.json")
    p.add_argument("video_id")
    p.add_argument("--dry-run", action="store_true", help="show the plan, grab nothing, write nothing")
    p.add_argument("--max-frames", type=int, default=SETTINGS["max_frames"])
    a = p.parse_args()

    ff = build_frames_file(a.video_id, a.dry_run, {"max_frames": a.max_frames})
    for w in ff.windows:
        label = f"{w.event_id} {w.event_type}" if w.kind == "event" else "silent gap"
        print(f"  {w.window_id:<16} [{format_time(w.start)}-{format_time(w.end)}] "
              f"p{w.priority} {label:<28} {len(w.frames)} frame(s)")
    print(f"\nWindows: {ff.window_count}   unique frames: {ff.frame_count} (cap {a.max_frames})")
    if ff.skipped_events:
        print(f"Skipped by the cap or FFmpeg: {', '.join(ff.skipped_events)}")
    if a.dry_run:
        print("Dry run: nothing saved.")
        return
    out = run_dir(a.video_id) / "frames.json"
    out.write_text(ff.model_dump_json(indent=2), encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
