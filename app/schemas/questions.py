"""
Task 7: Schema for "Questions to ask Dadi".

Every gap or doubt the pipeline finds becomes a short question that a
family member can ask Dadi. The UI (Developer B) shows this list, and the
answers can later fill the gaps in the recipe.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

QuestionKind = Literal[
    "missing_amount",       # "namak daalo" - no amount said
    "vague_amount",         # "thoda saa" - how much is that?
    "unclear_amount_owner", # "thoda saa daalo" - of what?
    "unclear_word",         # recording / matching unsure of a word
    "unconfirmed_step",     # only the LLM found it, low confidence
    "missing_time_or_cue",  # "bhuno" - for how long / until when?
    "mentioned_not_used",   # ingredient named but never added
]


class Question(BaseModel):
    id: str                                   # "q_001"
    kind: QuestionKind
    priority: Literal["high", "medium", "low"]
    question: str                             # what to ask Dadi, in simple English
    time_s: Optional[float] = None            # where in the video
    heard: Optional[str] = None               # Dadi's words at that moment (Roman)
    event_ids: list[str] = Field(default_factory=list)
    segment_ids: list[str] = Field(default_factory=list)


class QuestionsFile(BaseModel):
    video_id: str
    question_count: int = 0
    questions: list[Question] = Field(default_factory=list)
