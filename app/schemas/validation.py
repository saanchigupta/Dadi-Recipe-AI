"""
Task 9: Schema for validation.json (output of the validator agent).

The validator NEVER edits events.json. It writes its verdicts here, so the
original evidence stays untouched and Developer B's UI can show both.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

Verdict = Literal["confirmed", "corrected", "needs_dadi"]


class AgentVerdict(BaseModel):
    """What the model must answer (structured output) for ONE event."""
    verdict: Verdict = Field(description="confirmed = the event is right as written; "
                                         "corrected = a different ingredient/action was clearly said; "
                                         "needs_dadi = cannot be sure from the evidence")
    corrected_ingredient: Optional[str] = Field(None, description="only for 'corrected': the right ingredient (English name)")
    reason: str = Field(description="one short sentence, quoting the words or times used")


class ValidationResult(BaseModel):
    event_id: str
    type: str
    time_s: float
    heard: str                                   # Dadi's line (Roman), unchanged
    before_level: Literal["high", "medium", "low"]
    before_score: float
    agent_verdict: Optional[Verdict] = None      # what the model said (None = the model failed)
    verdict: Verdict                             # final, after our code's safety rules
    corrected_ingredient: Optional[str] = None
    reason: str
    guard_note: Optional[str] = None             # set when our code overruled the model
    tools_used: list[str] = Field(default_factory=list)
    used_vision: bool = False
    open_questions: list[str] = Field(default_factory=list)  # from questions_for_dadi.json
    seconds: float = 0.0


class ValidationFile(BaseModel):
    schema_version: str = "1.0"
    video_id: str
    llm_model: str
    vision_available: bool
    created_at: str
    checked_count: int
    counts: dict[str, int]
    results: list[ValidationResult]