"""
Task 11 step D (Module 11): Schemas for recipe_validated.json and questions_for_dadi_final.json.

recipe_validated.json is recipe_final.json (step C) PLUS the validator agent's
verdicts. It reuses the step C schema unchanged and only adds a summary and
one verdict per checked event. Nothing in recipe.json, evidence.json or
recipe_final.json is changed.
"""

from typing import Optional

from pydantic import BaseModel, Field

from app.schemas.final_recipe import FinalQuestion, FinalRecipe
from app.schemas.validation import ValidationResult


class EventVerdict(BaseModel):
    event_id: str
    label: str
    verdict: str                              # confirmed / corrected / needs_dadi
    corrected_ingredient: Optional[str] = None
    level_before: str                         # fused level from evidence.json
    level_after: str                          # after adding the verdict (same rules as step B)
    reason: str
    guard_note: Optional[str] = None
    used_vision: bool = False
    reused: bool = False                      # True = taken from an earlier, still valid validation.json


class ValidatedRecipe(FinalRecipe):
    validated_at: Optional[str] = None
    validator_model: Optional[str] = None
    validation_counts: dict[str, int] = Field(default_factory=dict)
    event_verdicts: list[EventVerdict] = Field(default_factory=list)


class FinalQuestionsFile(BaseModel):
    video_id: str
    created_at: Optional[str] = None
    question_count: int = 0
    resolved_count: int = 0                   # questions removed because the validator confirmed the event
    questions: list[FinalQuestion] = Field(default_factory=list)


__all__ = ["EventVerdict", "ValidatedRecipe", "FinalQuestionsFile", "ValidationResult"]
