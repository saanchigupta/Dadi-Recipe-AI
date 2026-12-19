"""
Task 11 step C (Modules 9-10): Schema for recipe_final.json.

recipe.json (Task 8) is NOT changed. recipe_final.json is built from it plus
evidence.json (step B), and adds what a beginner and the UI need:
  * Dadi's original phrase next to every amount, never replaced
  * a beginner estimate, clearly marked as an estimate, ingredient-aware
  * fused confidence (audio + video + validator) with the reasons
  * doneness cues with an English meaning and a video frame, when one was checked
  * technique phrases ("achhe se", "thoda-thoda karke") explained in English
  * one merged list of questions for Dadi
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"
Level = Literal["high", "medium", "low"]
AmountKind = Literal["measured", "estimate", "to_taste", "ambiguous", "not_stated"]


class Amount(BaseModel):
    phrase: Optional[str] = None            # Dadi's words, e.g. "thoda sa", "do chammach"
    kind: AmountKind
    text: str                               # what the beginner reads
    min: Optional[float] = None
    max: Optional[float] = None
    unit: Optional[str] = None              # "ml", "g", "count"
    is_estimate: bool                       # True = our estimate, not Dadi's measure
    basis: Optional[str] = None             # why this estimate: "andaaz unit 'spoon'", "'a little' for salt"
    needs_confirmation: bool


class FinalIngredient(BaseModel):
    name: str
    hindi: Optional[str] = None
    amounts: list[Amount]
    amount_text: str                        # one line: "thoda sa (about 1/4 to 1/2 tsp, estimate)"
    confidence: Level                       # lowest fused level of its events
    status: str                             # worst fused status of its events
    needs_review: bool
    review_reasons: list[str] = Field(default_factory=list)
    event_ids: list[str]
    frame_ids: list[str] = Field(default_factory=list)
    first_time_s: float


class Cue(BaseModel):
    original: Optional[str] = None          # "jab tak ghee chhod de"
    english: str                            # "until the ghee separates at the sides"
    frame_id: Optional[str] = None          # a frame from the cue's window (visual checkpoint)
    frame_path: Optional[str] = None
    video_check: Optional[str] = None       # yes / no / unclear / not_checked


class Technique(BaseModel):
    phrase: str                             # as Dadi said it
    english: str


class FinalStep(BaseModel):
    number: int
    title: str
    instruction: str
    written_by: str
    dadi_words: list[str]
    ingredients: list[str] = Field(default_factory=list)
    heat: Optional[str] = None
    duration: Optional[str] = None
    cue: Optional[Cue] = None
    techniques: list[Technique] = Field(default_factory=list)
    start_s: float
    end_s: float
    confidence: Level
    status: str
    needs_review: bool
    review_reasons: list[str] = Field(default_factory=list)
    event_ids: list[str]
    segment_ids: list[str]
    frame_ids: list[str] = Field(default_factory=list)


class FinalTip(BaseModel):
    original: str
    english: Optional[str] = None
    time_s: float
    confidence: Level
    event_id: str


class FinalQuestion(BaseModel):
    id: str
    source: Literal["task7", "fusion", "vision", "amount"]
    kind: str
    priority: Literal["high", "medium", "low"]
    question: str
    time_s: Optional[float] = None
    heard: Optional[str] = None
    event_ids: list[str] = Field(default_factory=list)


class SeenNotSpoken(BaseModel):
    start: float
    end: float
    items: list[str]
    seen: str
    frame_ids: list[str]


class DroppedItem(BaseModel):
    kind: Literal["ingredient", "step", "tip"]
    name: str
    reason: str


class FinalRecipe(BaseModel):
    schema_version: str = SCHEMA_VERSION
    video_id: str
    title: str
    servings: Optional[str] = None
    created_at: Optional[str] = None
    sources: dict[str, str] = Field(default_factory=dict)
    ingredients: list[FinalIngredient]
    steps: list[FinalStep]
    tips: list[FinalTip] = Field(default_factory=list)
    questions_for_dadi: list[FinalQuestion] = Field(default_factory=list)
    seen_not_spoken: list[SeenNotSpoken] = Field(default_factory=list)
    dropped: list[DroppedItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
