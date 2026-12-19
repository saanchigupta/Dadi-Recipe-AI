"""
Task 10.2 (Developer B): Ask the local vision model about video frames.
 
Uses Qwen3-VL through Ollama, on your own laptop, at Rs 0.
 
IMPORTANT: use the "instruct" tag. Plain `qwen3-vl:4b` is the THINKING
version in Ollama: it writes a long hidden reasoning first and is several
times slower on a CPU.
    ollama pull qwen3-vl:4b-instruct      (3.3 GB, default)
    ollama pull qwen3-vl:2b-instruct      (1.9 GB, if 4b is too slow)

"Keep 'seen' under 25 words. Keep 'visible_items' to clearly identifiable food items only. "Change the model in .env with  VISION_MODEL=qwen3-vl:2b-instruct
 
What this file gives the rest of the project:
 
    ask_frames(frame_paths, question)  -> {"seen", "agrees", "visible_items", "seconds"}
    ask_vision(frame, question)        -> short text (used by the validator agent)
 
Self-test / speed test (Task 10.2 on the roadmap: "time one frame on CPU"):
    python -m app.vision.vlm output/<video_id>/frames/frm_0030.0.jpg
    
"""
 
import argparse
import json
import os
import sys
import time
from pathlib import Path
 
from app.llm.ollama_client import check_ollama, get_client
from app.schemas.vision import VisionAnswer
 
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VISION_MODEL = "qwen3-vl:2b-instruct"
 
SYSTEM_PROMPT = (
    "You look at frames from a home cooking video and answer only in JSON. "
    "Describe only what is clearly visible. Never guess an ingredient from the question alone. "
    "If the thing asked about is not visible, blocked, blurry or you are not sure, answer agrees = \"unclear\". "
    "Powders and spices often look alike: if you cannot tell them apart, say \"unclear\". "
    "Keep 'seen' under 25 words. Keep 'visible_items' to clearly identifiable food items only. "
)
 
 
def get_vision_model() -> str:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    return os.getenv("VISION_MODEL", DEFAULT_VISION_MODEL)
 
 
def resolve_frame(frame: str) -> Path | None:
    """
    Find a frame file from what the agent passed in. Accepts:
      "output/vid/frames/frm_0074.5.jpg"  (as returned by get_frames)
      an absolute path
      "frm_0074.5.jpg" or "frm_0074.5"     (small models sometimes shorten the name)
    """
    frame = str(frame).strip().strip("'\"")
    for candidate in (Path(frame), PROJECT_ROOT / frame):
        if candidate.is_file():
            return candidate
    name = Path(frame).name
    if not name.endswith(".jpg"):
        name += ".jpg"
    matches = sorted((PROJECT_ROOT / "output").glob(f"*/frames/{name}"))
    return matches[0] if len(matches) == 1 else None
 
 
def ask_frames(frame_paths: list, question: str, model: str | None = None, retries: int = 1) -> dict:
    """
    Send 1 to 3 frames (in time order) and one question. Returns the VisionAnswer
    fields plus "seconds". Raises an error if the model fails twice.
    """
    model = model or get_vision_model()
    paths = [resolve_frame(p) for p in frame_paths]
    missing = [str(f) for f, p in zip(frame_paths, paths) if p is None]
    if missing:
        raise FileNotFoundError(f"Frame not found: {', '.join(missing)}")
    images = [p.read_bytes() for p in paths]
    intro = ("This is 1 frame of a cooking video." if len(images) == 1
             else f"These are {len(images)} frames of a cooking video, from the same few seconds, in time order.")
    prompt = f"{intro}\n{question}"
 
    client = get_client()
    start, last_error, text = time.time(), None, ""
    for attempt in range(retries + 1):
        response = client.chat(
            model=model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": prompt, "images": images}],
            format=VisionAnswer.model_json_schema(),   # forces this exact JSON shape
            options={
    "temperature": 0,
    "num_predict": 180,
},
            keep_alive="10m",
        )
        text = response.message.content
        try:
            answer = VisionAnswer.model_validate_json(text).model_dump()
            answer["seconds"] = round(time.time() - start, 1)
            return answer
        except Exception as err:
            last_error = err
            print(f"  (vision attempt {attempt + 1}: answer did not match the schema, retrying)")
    raise ValueError(f"Vision answer did not match the schema: {last_error}\nAnswer was: {text[:300]}")
 
 
def ask_vision(frame: str, question: str) -> str:
    """
    The function the validator agent's ask_vision tool calls (see app/agents/tools.py).
    Always returns short text, never raises, so the agent loop keeps going.
    """
    if resolve_frame(frame) is None:
        return f"Frame '{frame}' not found. Use a frame name exactly as get_frames returned it."
    try:
        a = ask_frames([frame], question)
    except Exception as err:
        return f"unclear: the vision model failed ({str(err)[:120]})"
    items = f" Visible items: {', '.join(a['visible_items'])}." if a["visible_items"] else ""
    return f"{a['agrees']}: {a['seen']}{items}"
 
 
# ---------------------------------------------------------------- self-test
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Ask the vision model about a frame (and time it)")
    p.add_argument("frames", nargs="+", help="1 to 3 frame JPG paths")
    p.add_argument("-q", "--question",
                   default="Is something being added to a pan, pot or bowl? Say what it looks like.")
    p.add_argument("--model")
    p.add_argument("--repeat", type=int, default=2, help="ask N times: the first includes loading the model")
    a = p.parse_args()
 
    model = a.model or get_vision_model()
    print(f"Checking Ollama and vision model '{model}' ...")
    check_ollama(model)
    for i in range(a.repeat):
        label = "first run, includes loading the model" if i == 0 else "model already loaded"
        answer = ask_frames(a.frames, a.question, model=model)
        print(f"\nRun {i + 1} ({label}): {answer['seconds']} s")
        print(json.dumps(answer, indent=2, ensure_ascii=False))
    print(f"\nSpeed per call with {len(a.frames)} frame(s): {answer['seconds']} s. "
          "If this is over about 20 s, try VISION_MODEL=qwen3-vl:2b-instruct.")
 
 
if __name__ == "__main__":
    main()
 