"""
Task 10.0 (Developer B): Check that the vision code fits YOUR project before running it.

The vision files were written against the shared copies of Developer A's code.
This script checks your local files have the same shape. It changes nothing.

Run:  python -m app.vision.check_setup <video_id>
Each line says OK or PROBLEM. Send Claude only the files named in a PROBLEM line.
"""

import inspect
import json
import shutil
import sys

from app.vision.frames import run_dir

results = []


def check(name: str, ok: bool, problem: str = "") -> None:
    results.append(ok)
    print(f"  {'OK     ' if ok else 'PROBLEM'} {name}" + ("" if ok else f"\n          -> {problem}"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m app.vision.check_setup <video_id>")
    vid = sys.argv[1]
    folder = run_dir(vid)
    print(f"Checking the vision setup for '{vid}' ({folder})")

    check("ffmpeg and ffprobe found", bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
          "install FFmpeg and add its bin folder to PATH")

    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    check("meta.json has video_path and duration_s", {"video_path", "duration_s"} <= meta.keys(),
          f"share output/{vid}/meta.json")

    tr_path = folder / "transcript.json"
    tr = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else {}
    segs = tr.get("segments", [])
    check("transcript.json has segments with start/end",
          bool(segs) and all("start" in s and "end" in s for s in segs),
          f"share the first 2 segments of output/{vid}/transcript.json")

    try:
        from app.schemas.events import EventsFile
        ef = EventsFile(**json.loads((folder / "events.json").read_text(encoding="utf-8")))
        e = ef.events[0] if ef.events else None
        fields_ok = e is not None and all(hasattr(e, f) for f in
                                          ("type", "ingredient", "action", "cue", "cue_english", "heat",
                                           "quantity", "review", "confidence", "evidence"))
        check(f"events.json loads with EventsFile ({ef.event_count} events)", fields_ok,
              "share app/schemas/events.py")
    except Exception as err:
        check("events.json loads with EventsFile", False,
              f"{str(err)[:150]} -> share app/schemas/events.py and the first 2 events of events.json")

    try:
        from app.llm import ollama_client
        ok = all(hasattr(ollama_client, f) for f in ("get_client", "check_ollama"))
        check("app/llm/ollama_client.py has get_client and check_ollama", ok, "share app/llm/ollama_client.py")
    except Exception as err:
        check("app/llm/ollama_client.py imports", False, f"{err} -> share app/llm/ollama_client.py")

    try:
        from app.agents import tools
        sig = str(inspect.signature(tools.set_vision_backend))
        check("app/agents/tools.py has set_vision_backend(get_frames_fn, ask_vision_fn)",
              sig == "(get_frames_fn, ask_vision_fn) -> None", f"signature is {sig}: share app/agents/tools.py")
    except Exception as err:
        check("app/agents/tools.py has set_vision_backend", False, f"{err} -> share app/agents/tools.py")

    try:
        from app.llm.ollama_client import get_client
        from app.vision.vlm import get_vision_model
        model = get_vision_model()
        names = [m.model for m in get_client().list().models]
        check(f"Ollama running and '{model}' downloaded", model in names,
              f"run: ollama pull {model}   (installed: {', '.join(names) or 'none'})")
    except Exception as err:
        check("Ollama running", False, f"open the Ollama app ({str(err)[:80]})")

    print(f"\n{sum(results)}/{len(results)} checks passed.")


if __name__ == "__main__":
    main()
