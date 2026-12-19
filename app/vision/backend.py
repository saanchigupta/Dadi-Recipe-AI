"""
Task 10.5 (Developer B): Plug vision into Developer A's validator agent.

Developer A's app/agents/tools.py has a plug-in point:
    set_vision_backend(get_frames_fn, ask_vision_fn)
Until it is called, the agent's get_frames / ask_vision tools answer
"Vision is not available yet". enable_vision() connects our real functions:

    get_frames_fn(video_id, t_start, t_end) -> list of frame paths   (app/vision/frames.py)
    ask_vision_fn(frame_path, question)     -> short text answer     (app/vision/vlm.py)

Used by:  python -m app.agents.validator <video_id> --vision
"""

from app.agents.tools import set_vision_backend
from app.llm.ollama_client import check_ollama
from app.vision.frames import get_frames
from app.vision.vlm import ask_vision, get_vision_model


def enable_vision() -> str:
    """Check the vision model is installed, then connect it. Returns the model name."""
    model = get_vision_model()
    check_ollama(model)            # stops with a clear message if Ollama or the model is missing
    set_vision_backend(get_frames, ask_vision)
    print(f"Vision ON for the validator: '{model}'")
    return model
