"""
Task 9.3: The tools the agents may call.

A "tool" is a normal Python function with the @tool decorator. Strands
reads its name, docstring and arguments and shows them to the model, so
the docstrings below are written FOR the model. Keep them short and exact.

make_tools(video_id) builds the tools for one video and also returns a
`log` list: every tool call and the timestamps it returned are recorded,
so after the agent answers, our code can check its citations are real.

get_frames / ask_vision belong to Developer B (video + vision).
Until B's code exists they honestly say "vision not available".
B plugs in real functions with set_vision_backend(get_frames_fn, ask_vision_fn).
"""

import re

from strands import tool

from app.agents import data

# ---- Developer B's plug-in point -------------------------------------------
_VISION = {"get_frames": None, "ask_vision": None}


def set_vision_backend(get_frames_fn, ask_vision_fn) -> None:
    """
    Developer B calls this once at start-up:
      get_frames_fn(video_id, t_start, t_end) -> list of frame paths
      ask_vision_fn(frame_path, question)     -> short text answer
    """
    _VISION["get_frames"] = get_frames_fn
    _VISION["ask_vision"] = ask_vision_fn


def vision_available() -> bool:
    return _VISION["get_frames"] is not None and _VISION["ask_vision"] is not None


TIME_RE = re.compile(r"(\d\d:\d\d\.\d)")   # every start AND end time a tool returned


def _record(log: list, name: str, args: dict, result: str) -> str:
    log.append({"tool": name, "args": args, "times": TIME_RE.findall(result)})
    return result


def make_tools(video_id: str) -> tuple[dict, list]:
    """Return ({tool_name: tool}, log) for one video."""
    log: list = []

    @tool
    def search_transcript(term: str) -> str:
        """Search Dadi's spoken words in the video. English or Hindi words both work
        (e.g. "milk" also finds "doodh"). Returns lines that start with [start-end] time.

        Args:
            term: one word or short phrase, e.g. "ghee", "aanch", "cardamom"
        """
        hits = data.search_transcript(video_id, term)
        if not hits:
            result = f"No line in the video mentions '{term}'."
        else:
            result = "\n".join(f"{h['time']} {h['text_roman']}"
                               + ("" if h["asr_status"] == "ok" else f"  (transcript {h['asr_status']})")
                               for h in hits)
        return _record(log, "search_transcript", {"term": term}, result)

    @tool
    def get_recipe() -> str:
        """Get the full recipe made from the video: ingredients with amounts and
        numbered steps, each with its [start-end] time in the video."""
        return _record(log, "get_recipe", {}, data.recipe_text(video_id))

    @tool
    def scale_recipe(factor: float) -> str:
        """Scale ingredient amounts. factor 2 = double, 0.5 = half, 1.5 = one and a half.
        Spices, salt and sugar are marked 'adjust to taste'. Unknown amounts stay unknown.

        Args:
            factor: how many times the original recipe, e.g. 2
        """
        return _record(log, "scale_recipe", {"factor": factor}, data.scale_recipe(video_id, factor))

    @tool
    def get_tips() -> str:
        """Get Dadi's tips and her signs that a step is done, with times."""
        return _record(log, "get_tips", {}, data.tips_text(video_id))

    @tool
    def get_frames(t_start: float, t_end: float) -> str:
        """Get video frames between two times (seconds). Returns frame names to pass to ask_vision.

        Args:
            t_start: start time in seconds
            t_end: end time in seconds
        """
        if not vision_available():
            return _record(log, "get_frames", {"t_start": t_start, "t_end": t_end},
                           "Vision is not available yet. Decide from the transcript only.")
        frames = _VISION["get_frames"](video_id, t_start, t_end)
        return _record(log, "get_frames", {"t_start": t_start, "t_end": t_end},
                       "\n".join(str(f) for f in frames) or "No frames in that window.")

    @tool
    def ask_vision(frame: str, question: str) -> str:
        """Ask a question about one video frame, e.g. "Is the ingredient in the bowl raisins?".

        Args:
            frame: a frame name returned by get_frames
            question: a short yes/no or 'what is' question
        """
        if not vision_available():
            return _record(log, "ask_vision", {"frame": frame, "question": question},
                           "Vision is not available yet. Decide from the transcript only.")
        answer = _VISION["ask_vision"](frame, question)
        return _record(log, "ask_vision", {"frame": frame, "question": question}, f"VISION: {answer}")

    tools = {t.tool_name: t for t in (search_transcript, get_recipe, scale_recipe,
                                      get_tips, get_frames, ask_vision)}
    return tools, log