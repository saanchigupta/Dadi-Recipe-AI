"""
Task 11 step B (Module 8): Schema for evidence.json.

evidence.json puts ALL the evidence about each cooking event in one place:
  audio      - Task 7 confidence (from Whisper quality, lexicon, LLM agreement)
  vision     - Task 10 visual check of the frames around the event
  validator  - Task 9 agent verdict (only if validation.json exists)
  fused      - one final confidence, computed by RULES IN CODE, with every reason

events.json, vision.json and validation.json are NOT changed.
The final recipe (step C) reads this file.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"
Level = Literal["high", "medium", "low"]
FusedStatus = Literal["supported", "audio_only", "conflict", "corrected", "needs_dadi"]


class AudioEvidence(BaseModel):
    level: Level
    score: float
    reasons: list[str] = Field(default_factory=list)
    asr_status: Optional[str] = None
    min_word_prob: Optional[float] = None


class VisionEvidence(BaseModel):
    status: Literal["yes", "no", "unclear", "not_checked"]
    window_id: Optional[str] = None
    frame_ids: list[str] = Field(default_factory=list)
    seen: Optional[str] = None
    visible_items: list[str] = Field(default_factory=list)
    note: Optional[str] = None                   # rule note from Task 10, or why it was ignored


class ValidatorEvidence(BaseModel):
    verdict: Literal["confirmed", "corrected", "needs_dadi"]
    corrected_ingredient: Optional[str] = None
    used_vision: bool = False
    reason: str = ""


class FusedConfidence(BaseModel):
    level: Level
    score: float = Field(..., ge=0, le=1)
    status: FusedStatus
    needs_review: bool
    reasons: list[str] = Field(default_factory=list)   # every change from the audio score, in order


class EvidenceItem(BaseModel):
    event_id: str
    type: str
    label: str                                    # "add ghee (do chammach)", for people
    start: float
    end: float
    segment_ids: list[str]
    heard: str                                    # Dadi's words (Roman), unchanged
    audio: AudioEvidence
    vision: VisionEvidence
    validator: Optional[ValidatorEvidence] = None
    fused: FusedConfidence


class UnspokenCandidate(BaseModel):
    """Food the camera saw in a silent stretch that no event mentions. Always needs Dadi."""
    window_id: str
    start: float
    end: float
    frame_ids: list[str]
    items: list[str]
    seen: str


class EvidenceFile(BaseModel):
    schema_version: str = SCHEMA_VERSION
    video_id: str
    created_at: Optional[str] = None
    inputs: dict[str, str] = Field(default_factory=dict)       # which files were used
    warnings: list[str] = Field(default_factory=list)          # e.g. stale vision results ignored
    counts: dict[str, int] = Field(default_factory=dict)       # fused status counts
    items: list[EvidenceItem] = Field(default_factory=list)
    unspoken_candidates: list[UnspokenCandidate] = Field(default_factory=list)
