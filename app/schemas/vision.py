"""
Task 10 (Developer B): Schemas for the Vision Branch.

Two files are written per video, next to events.json:

  output/<video_id>/frames.json   (Task 10.3, select_frames.py)
      Which video moments we grab as pictures, and why.
      One "window" per cooking event, plus a few windows in long
      silent gaps where Dadi may be doing something without talking.

  output/<video_id>/vision.json   (Task 10.4, visual_check.py)
      What the vision model saw in each window, and whether that
      agrees with what Dadi said.

The vision model only fills the SMALL form (VisionAnswer).
Times, ids and paths are always filled by our own code, never by the model.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = "1.0"

WindowKind = Literal["event", "gap"]          # event = Dadi said something; gap = silent stretch
Agrees = Literal["yes", "no", "unclear"]


# ===========================================================================
# frames.json
# ===========================================================================

class Frame(BaseModel):
    frame_id: str                             # "frm_0074.2" (built from the time, so it is unique)
    t: float = Field(..., ge=0)               # seconds from the start of the video
    path: str                                 # "output/<video_id>/frames/frm_0074.2.jpg"


class FrameWindow(BaseModel):
    window_id: str                            # "win_evt_0012" or "win_gap_003"
    kind: WindowKind
    event_id: Optional[str] = None            # only for kind == "event"
    event_type: Optional[str] = None          # copied from events.json, e.g. "add_ingredient"
    start: float = Field(..., ge=0)           # window start (event start - 2 s, clipped)
    end: float = Field(..., ge=0)             # window end   (event end + 4 s, clipped)
    priority: int = 0                         # higher = kept first when we hit the frame cap
    frames: list[Frame] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        if self.end < self.start:
            raise ValueError("window end is before its start")
        if self.kind == "event" and not self.event_id:
            raise ValueError("an 'event' window needs an event_id")
        return self


class FramesFile(BaseModel):
    schema_version: str = SCHEMA_VERSION
    video_id: str
    video_duration_s: float
    settings: dict = Field(default_factory=dict)   # window sizes and caps used, for the report
    created_at: Optional[str] = None
    frame_count: int = 0
    window_count: int = 0
    skipped_events: list[str] = Field(default_factory=list)   # events dropped by the frame cap
    windows: list[FrameWindow] = Field(default_factory=list)

    @model_validator(mode="after")
    def _count(self):
        self.window_count = len(self.windows)
        self.frame_count = len({f.frame_id for w in self.windows for f in w.frames})
        ids = [w.window_id for w in self.windows]
        if len(ids) != len(set(ids)):
            raise ValueError("window ids must be unique")
        return self


# ===========================================================================
# What the vision model fills in (small on purpose)
# ===========================================================================

class VisionAnswer(BaseModel):
    seen: str = Field(..., description="One or two short sentences: only what is clearly visible.")
    agrees: Agrees = Field(..., description="yes = the frames clearly show what Dadi said; "
                                            "no = the frames clearly show something different; "
                                            "unclear = not visible, blocked, blurry or not sure")
    visible_items: list[str] = Field(default_factory=list,
                                     description="Food items clearly visible, short English names. Empty if unsure.")


# ===========================================================================
# vision.json
# ===========================================================================

class VisionCheck(BaseModel):
    window_id: str
    kind: WindowKind
    event_id: Optional[str] = None
    event_type: Optional[str] = None
    start: float
    end: float
    frame_ids: list[str] = Field(..., min_length=1)
    question: str                             # exactly what we asked the model
    seen: str                                 # model's description
    agrees: Agrees                            # after our code's safety rules
    model_agrees: Optional[Agrees] = None     # what the model said before the rules
    visible_items: list[str] = Field(default_factory=list)
    rule_note: Optional[str] = None           # set when our code changed the model's answer
    model: str
    seconds: float = 0.0
    error: Optional[str] = None               # filled if the model failed; agrees is then "unclear"


class VisionFile(BaseModel):
    schema_version: str = SCHEMA_VERSION
    video_id: str
    vision_model: str
    created_at: Optional[str] = None
    check_count: int = 0
    counts: dict[str, int] = Field(default_factory=dict)      # {"yes": 5, "unclear": 9, ...}
    total_seconds: float = 0.0
    checks: list[VisionCheck] = Field(default_factory=list)

    @model_validator(mode="after")
    def _count(self):
        self.check_count = len(self.checks)
        counts: dict[str, int] = {}
        for c in self.checks:
            counts[c.agrees] = counts.get(c.agrees, 0) + 1
        self.counts = counts
        self.total_seconds = round(sum(c.seconds for c in self.checks), 1)
        return self
