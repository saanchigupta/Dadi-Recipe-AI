"""
Task 10.1 (Developer B): Grab single pictures ("frames") from the video.

We never extract every frame. A 5-minute video has about 9,000 frames, and
the vision model needs several seconds per picture on a laptop CPU. Instead
we grab only the few moments we need, by time, with FFmpeg.

What this file gives the rest of the project:

    grab_frame(video_path, t, out_path)          -> one JPG at time t
    window_times(start, end, duration, ...)      -> which times to grab for one event
    get_frames(video_id, t_start, t_end)         -> list of frame paths (used by the validator agent)

Frames are saved in   output/<video_id>/frames/frm_0074.5.jpg
The name comes from the time, so a frame that two events need is grabbed once.

It reads output/<video_id>/meta.json (written by Task 1) to find the video
file and its length, so it works for any cooking video.

Self-test:  python -m app.vision.frames <video_id> --at 30
            python -m app.vision.frames <video_id> --window 30 40
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from app.audio.extract_audio import check_ffmpeg_installed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "output"

MAX_SIDE = 640          # longest side of a saved frame in pixels: smaller = faster vision model
JPEG_QUALITY = 3        # FFmpeg scale 2 (best) to 31 (worst); 3 is sharp and small
SNAP_S = 0.5            # round times to 0.5 s so nearby events share the same frame file
END_MARGIN_S = 0.2      # never ask for a frame in the last 0.2 s (FFmpeg may return nothing)
MAX_WINDOW_S = 30.0     # get_frames: the agent may not ask for more than 30 s at once


# ---------------------------------------------------------------- paths
def run_dir(video_id: str) -> Path:
    return OUTPUT_ROOT / video_id


def load_meta(video_id: str) -> dict:
    """Read meta.json from Task 1. We need 'video_path' and 'duration_s'."""
    path = run_dir(video_id) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run Task 1 (extract_audio) for '{video_id}' first.")
    meta = json.loads(path.read_text(encoding="utf-8"))
    for key in ("video_path", "duration_s"):
        if key not in meta:
            raise KeyError(f"meta.json has no '{key}'. Re-run Task 1 for '{video_id}'.")
    if not Path(meta["video_path"]).exists():
        raise FileNotFoundError(f"The video in meta.json was moved or deleted: {meta['video_path']}")
    return meta


def frame_id(t: float) -> str:
    """74.5 -> 'frm_0074.5'. Four digits = videos up to 2.7 hours."""
    return f"frm_{t:06.1f}"


def frame_path(video_id: str, t: float) -> Path:
    return run_dir(video_id) / "frames" / f"{frame_id(t)}.jpg"


def relative(path: Path) -> str:
    """Store paths relative to the project folder, with '/' so they work on any computer."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


# ---------------------------------------------------------------- times
def snap(t: float) -> float:
    return round(round(t / SNAP_S) * SNAP_S, 1)


def clamp_time(t: float, duration: float) -> float:
    return max(0.0, min(t, max(0.0, duration - END_MARGIN_S)))


def window_times(start: float, end: float, duration: float,
                 before: float = 2.0, after: float = 4.0, n: int = 3) -> tuple[float, float, list[float]]:
    """
    Pick n times inside [start - before, end + after], clipped to the video.

    Cooks often say a thing a moment before or after they do it, so the window
    reaches 2 s back and 4 s forward. The n times are spread evenly through
    the window (centres of n equal parts), then snapped to 0.5 s.

    Returns (window_start, window_end, times). Times are sorted and unique.
    """
    w_start = clamp_time(start - before, duration)
    w_end = clamp_time(end + after, duration)
    if w_end < w_start:
        w_end = w_start
    if n <= 0:
        return w_start, w_end, []
    step = (w_end - w_start) / n
    times = sorted({clamp_time(snap(w_start + step * (i + 0.5)), duration) for i in range(n)})
    return round(w_start, 2), round(w_end, 2), times


# ---------------------------------------------------------------- FFmpeg
def grab_frame(video_path, t: float, out_path: Path, overwrite: bool = False) -> Path | None:
    """
    Save the frame at time t (seconds) as a JPG whose longest side is at most 640 px.
    Returns the path, or None if FFmpeg could not get a frame there.
    """
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Shrink so the LONGEST side is at most MAX_SIDE (works for phone videos held upright too).
    scale = (f"scale=w='if(gt(iw,ih),min({MAX_SIDE},iw),-2)'"
             f":h='if(gt(iw,ih),-2,min({MAX_SIDE},ih))'")
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{t:.2f}",          # -ss BEFORE -i = jump straight to the time (fast)
        "-i", str(video_path),
        "-frames:v", "1",           # one picture only
        "-vf", scale,
        "-q:v", str(JPEG_QUALITY),
        str(out_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        if out_path.exists():
            out_path.unlink()
        print(f"  ! no frame at {t:.1f} s: {result.stderr.strip()[-200:] or 'FFmpeg returned nothing'}")
        return None
    return out_path


def grab_times(video_id: str, times: list[float], meta: dict | None = None) -> list[dict]:
    """Grab several times for one video. Returns [{frame_id, t, path}] for the frames that worked."""
    meta = meta or load_meta(video_id)
    frames = []
    for t in times:
        path = grab_frame(meta["video_path"], t, frame_path(video_id, t))
        if path is not None:
            frames.append({"frame_id": frame_id(t), "t": t, "path": relative(path)})
    return frames


# ---------------------------------------------------------------- for the validator agent
def get_frames(video_id: str, t_start: float, t_end: float, n: int = 3) -> list[str]:
    """
    The function the validator agent's get_frames tool calls (see app/agents/tools.py).
    Returns up to n frame paths between t_start and t_end, e.g.
        ["output/gajar_ka_halwa/frames/frm_0074.5.jpg", ...]
    No extra window is added here: the agent asked for exact times.
    """
    meta = load_meta(video_id)
    duration = float(meta["duration_s"])
    t_start, t_end = sorted((float(t_start), float(t_end)))
    t_end = min(t_end, t_start + MAX_WINDOW_S)
    _, _, times = window_times(t_start, t_end, duration, before=0.0, after=0.0, n=n)
    return [f["path"] for f in grab_times(video_id, times, meta)]


# ---------------------------------------------------------------- self-test
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Grab frames from a processed video")
    p.add_argument("video_id")
    p.add_argument("--at", type=float, help="grab one frame at this second")
    p.add_argument("--window", type=float, nargs=2, metavar=("START", "END"),
                   help="grab 3 frames between START and END seconds")
    a = p.parse_args()

    check_ffmpeg_installed()
    meta = load_meta(a.video_id)
    print(f"Video: {meta['video_path']}  ({meta['duration_s']} s)")
    if a.at is not None:
        frames = grab_times(a.video_id, [clamp_time(snap(a.at), float(meta['duration_s']))], meta)
    elif a.window:
        frames = [{"path": p} for p in get_frames(a.video_id, *a.window)]
    else:
        sys.exit("Give --at SECONDS or --window START END")
    for f in frames:
        print(f"  saved {f['path']}")
    print(f"{len(frames)} frame(s) saved." if frames else "No frames saved.")


if __name__ == "__main__":
    main()
