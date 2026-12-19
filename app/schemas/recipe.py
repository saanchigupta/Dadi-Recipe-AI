"""
Task 8: Schema for the final recipe (recipe.json).

Every ingredient, step and tip points back to the events (and so to the
exact seconds of video) it came from, and carries a confidence level.
Developer B's UI reads this file: click a step -> seek the video to start_s.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from app.schemas.events import Quantity
from app.schemas.questions import Question

Level = Literal["high", "medium", "low"]


class RecipeIngredient(BaseModel):
    name: str                                # "milk" (lexicon key)
    hindi: Optional[str] = None              # "doodh"
    amounts: list[Quantity] = Field(default_factory=list)   # every amount Dadi said for it
    amount_text: str                         # "aadha leetar (500 ml)" or "not stated: ask Dadi"
    confidence: Level
    needs_review: bool = False
    event_ids: list[str] = Field(..., min_length=1)
    first_time_s: float = Field(..., ge=0)


class RecipeStep(BaseModel):
    number: int = Field(..., ge=1)
    title: str = Field(..., min_length=1)
    instruction: str = Field(..., min_length=1)   # beginner-friendly English
    written_by: Literal["llm", "template"]   # template = safe fallback text built by code
    dadi_words: list[str]                    # her exact lines (Roman), never rewritten
    ingredients: list[str] = Field(default_factory=list)
    heat: Optional[str] = None               # "low"
    duration: Optional[str] = None           # "15 minute"
    doneness_cue: Optional[str] = None       # "until the ghee separates at the sides"
    start_s: float = Field(..., ge=0)        # UI: seek the video here
    end_s: float = Field(..., ge=0)
    confidence: Level
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    event_ids: list[str] = Field(..., min_length=1)
    segment_ids: list[str] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _check_times(self):
        if self.end_s < self.start_s:
            raise ValueError("step end_s cannot be before start_s")
        return self


class RecipeTip(BaseModel):
    original: str                            # Dadi's words
    english: Optional[str] = None
    time_s: float = Field(..., ge=0)
    confidence: Level
    event_id: str


class Recipe(BaseModel):
    schema_version: str = "1.0"
    video_id: str
    title: str = Field(..., min_length=1)
    servings: Optional[str] = None           # only if Dadi said it; never guessed
    ingredients: list[RecipeIngredient]
    steps: list[RecipeStep]
    tips: list[RecipeTip] = Field(default_factory=list)
    questions_for_dadi: list[Question] = Field(default_factory=list)
    llm_model: Optional[str] = None
    created_at: Optional[str] = None

    @model_validator(mode="after")
    def _check_steps_order(self):
        numbers = [step.number for step in self.steps]
        if numbers != list(range(1, len(self.steps) + 1)):
            raise ValueError("recipe step numbers must be sequential starting at 1")
        return self
