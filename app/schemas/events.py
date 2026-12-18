"""
Task 5.2 (step 1): The Cooking Event schema.

A "schema" is a fixed form that every cooking event must fill in.
Pydantic checks the form for us: wrong types, missing fields or impossible
values (like end time before start time) are rejected with a clear error.

There are TWO forms in this file:

  1. LLMEvent / LLMSegmentResult
     The SMALL form the local LLM fills in for one transcript line.
     Small on purpose: a 4B model makes fewer mistakes with fewer fields.
     It has NO timestamps and NO confidence: the LLM never invents those.

  2. CookingEvent / EventsFile
     The FULL form saved in events.json. Our own code fills it by combining
     the LLM answer with facts we already have:
       - timestamps and text from Whisper            (Task 2/3)
       - ASR quality status and word probabilities   (Task 3.3)
       - lexicon terms, quantities and review flags  (Task 4)
     Task 7 later fills the "confidence" block.

Developer B: import CookingEvent / EventsFile from here to read events.json.
"""

import json
import sys
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError, model_validator

SCHEMA_VERSION = "1.0"

# ---------------------------------------------------------------------------
# Allowed values ("Literal" = only these exact words are accepted)
# ---------------------------------------------------------------------------
EventType = Literal[
    "add_ingredient",   # "do chammach ghee daalo"
    "action",           # "chalaate raho", "kaddookas karo", "bhuno"
    "heat",             # "dheemi aanch par", "gas band kar do", "180 degree"
    "timing",           # "15 minute tak pakaao", "ubaal aane tak"
    "doneness_cue",     # "jab tak ghee chhod de"
    "tip",              # "isse halwa chipakta nahi"
]
HeatLevel = Literal["off", "low", "medium", "high", "unknown"]
QuantityStatus = Literal["stated", "vague", "not_stated"]
ReviewSource = Literal["asr", "lexicon", "llm", "rules"]


# ===========================================================================
# 1. What the LLM fills in (one transcript line -> zero or more events)
# ===========================================================================

class LLMEvent(BaseModel):
    type: EventType
    ingredient: Optional[str] = Field(None, description="English ingredient name, e.g. 'ghee'. Only if spoken.")
    quantity_phrase: Optional[str] = Field(None, description="Amount EXACTLY as spoken, e.g. 'do chammach'. Never invent.")
    action: Optional[str] = Field(None, description="English verb, e.g. 'stir', 'roast', 'add'.")
    heat_level: Optional[HeatLevel] = None
    temperature_c: Optional[float] = Field(None, description="Only if a number of degrees is spoken.")
    duration_phrase: Optional[str] = Field(None, description="Time EXACTLY as spoken, e.g. '15 minute'.")
    cue_phrase: Optional[str] = Field(None, description="Doneness cue EXACTLY as spoken.")
    tip_english: Optional[str] = Field(None, description="Short English meaning of a tip.")
    evidence_words: str = Field(..., description="The exact words from the line that support this event.")


class LLMSegmentResult(BaseModel):
    events: list[LLMEvent] = Field(default_factory=list,
                                   description="Empty list if the line is chatter with no cooking content.")


# ===========================================================================
# 2. What we save in events.json
# ===========================================================================

class Review(BaseModel):
    """Why someone should double-check this item. Copied forward, never thrown away."""
    needs_review: bool = False
    reasons: list[str] = Field(default_factory=list)
    sources: list[ReviewSource] = Field(default_factory=list)


class Quantity(BaseModel):
    """An amount. Mirrors Task 4 quantities, plus a status for missing amounts."""
    status: QuantityStatus
    phrase: Optional[str] = None             # "do chammach", "thoda saa" (Dadi's words)
    number: Optional[float] = None           # 2
    unit: Optional[str] = None               # "spoon" (Dadi's measure)
    range_unit: Optional[Literal["ml", "g", "cm", "count"]] = None
    min: Optional[float] = None              # 10
    max: Optional[float] = None              # 30
    beginner: Optional[str] = None           # "10 to 30 ml (about 2 to 6 tsp)"
    from_lexicon: bool = False               # True = found by Task 4 rules, not guessed by the LLM

    @model_validator(mode="after")
    def _check(self):
        if self.status == "stated" and not self.phrase:
            raise ValueError("a 'stated' quantity needs the spoken phrase")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("quantity min is bigger than max")
        return self


class Heat(BaseModel):
    level: HeatLevel = "unknown"
    temperature_c: Optional[float] = None
    phrase: Optional[str] = None             # "dheemi aanch par"


class Duration(BaseModel):
    phrase: Optional[str] = None             # "15 minute", "ubaal aane tak"
    min_minutes: Optional[float] = None
    max_minutes: Optional[float] = None
    until_cue: bool = False                  # True = "until something happens", not a clock time


class Evidence(BaseModel):
    """Where in the video this event comes from. Every event MUST have this."""
    segment_ids: list[str] = Field(..., min_length=1)
    start: float = Field(..., ge=0)          # seconds from the start of the video
    end: float = Field(..., ge=0)
    text: str                                # Whisper's original words (Devanagari/mixed)
    text_roman: Optional[str] = None         # Roman Hinglish from Task 3.2
    evidence_words: Optional[str] = None     # the part of the line the LLM pointed to
    asr_status: Optional[Literal["ok", "check", "suspicious"]] = None   # Task 3.3
    min_word_prob: Optional[float] = Field(None, ge=0, le=1)

    @model_validator(mode="after")
    def _check(self):
        if self.end < self.start:
            raise ValueError("evidence end time is before start time")
        return self


class Confidence(BaseModel):
    """Filled in Task 7 by rules in code. Never taken from the LLM."""
    level: Literal["high", "medium", "low"]
    score: float = Field(..., ge=0, le=1)
    reasons: list[str] = Field(default_factory=list)


class CookingEvent(BaseModel):
    id: str                                  # "evt_0001"
    type: EventType
    ingredient: Optional[str] = None
    quantity: Optional[Quantity] = None
    action: Optional[str] = None
    heat: Optional[Heat] = None
    duration: Optional[Duration] = None
    cue: Optional[str] = None                # doneness cue as spoken
    cue_english: Optional[str] = None
    tip_original: Optional[str] = None       # Dadi's exact words, never rewritten
    tip_english: Optional[str] = None
    evidence: Evidence
    review: Review = Field(default_factory=Review)
    # Which method found this event (Task 5.3): "rules" (lexicon), "llm" (Qwen), or both.
    # Found by both = stronger evidence; Task 7 uses this.
    found_by: list[Literal["rules", "llm"]] = Field(default_factory=list)
    confidence: Optional[Confidence] = None  # Task 7

    @model_validator(mode="after")
    def _check_required_parts(self):
        needs = {
            "add_ingredient": ("ingredient", self.ingredient),
            "heat": ("heat", self.heat),
            "timing": ("duration", self.duration),
            "doneness_cue": ("cue", self.cue),
            "tip": ("tip_original", self.tip_original),
        }
        if self.type in needs and not needs[self.type][1]:
            raise ValueError(f"a '{self.type}' event needs '{needs[self.type][0]}'")
        if self.type == "add_ingredient" and self.quantity is None:
            raise ValueError("add_ingredient needs a quantity (use status 'not_stated' if none was said)")
        return self


class EventsFile(BaseModel):
    """The whole events.json file."""
    schema_version: str = SCHEMA_VERSION
    video_id: str
    llm_model: Optional[str] = None
    asr_model: Optional[str] = None

    # Task 6 metadata
    created_at: Optional[str] = None
    source: Optional[str] = None
    video_duration_s: Optional[float] = None
    type_counts: dict[str, int] = Field(default_factory=dict)
    needs_review_count: int = 0

    event_count: int = 0
    events: list[CookingEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def _count(self):
        self.event_count = len(self.events)
        self.needs_review_count = sum(
            1 for e in self.events if e.review.needs_review
        )

        counts = {}
        for e in self.events:
            counts[e.type] = counts.get(e.type, 0) + 1

        self.type_counts = counts

        ids = [e.id for e in self.events]
        if len(ids) != len(set(ids)):
            raise ValueError("event ids must be unique")

        return self


# ---------------------------------------------------------------------------
# Self-test: python -m app.schemas.events
# ---------------------------------------------------------------------------

def _sample_events() -> list[dict]:
    """Hand-made examples of every event type, based on our Gajar Ka Halwa lines."""
    def ev(seg, start, end, text):
        return {"segment_ids": [seg], "start": start, "end": end, "text": text, "text_roman": text,
                "asr_status": "ok", "min_word_prob": 0.82}
    return [
        {"id": "evt_0001", "type": "add_ingredient", "ingredient": "ghee", "action": "add",
         "quantity": {"status": "stated", "phrase": "do chammad", "number": 2, "unit": "spoon",
                      "range_unit": "ml", "min": 10, "max": 30,
                      "beginner": "10 to 30 ml (about 2 to 6 tsp)", "from_lexicon": True},
         "evidence": ev("seg_0012", 46.9, 49.8, "do chammad desi gee daalo")},
        {"id": "evt_0002", "type": "add_ingredient", "ingredient": "sugar", "action": "add",
         "quantity": {"status": "vague", "phrase": "thoda saa", "beginner": "a small amount", "from_lexicon": True},
         "evidence": ev("seg_0015", 55.0, 58.2, "thoda saa cheeni daalo"),
         "review": {"needs_review": True, "reasons": ["vague amount: ask Dadi"], "sources": ["lexicon"]}},
        {"id": "evt_0003", "type": "add_ingredient", "ingredient": "salt", "action": "add",
         "quantity": {"status": "not_stated"},
         "evidence": ev("seg_0016", 58.2, 60.0, "namak daalo"),
         "review": {"needs_review": True, "reasons": ["quantity not stated"], "sources": ["rules"]}},
        {"id": "evt_0004", "type": "heat", "heat": {"level": "low", "phrase": "dheemi aanch par"},
         "evidence": ev("seg_0017", 60.0, 63.5, "dheemi aanch par bhuno")},
        {"id": "evt_0005", "type": "action", "action": "roast",
         "evidence": ev("seg_0017", 60.0, 63.5, "dheemi aanch par bhuno")},
        {"id": "evt_0006", "type": "timing",
         "duration": {"phrase": "15 minute", "min_minutes": 15, "max_minutes": 15},
         "evidence": ev("seg_0018", 63.5, 66.0, "15 minute tak pakaao")},
        {"id": "evt_0007", "type": "doneness_cue", "cue": "jab tak ghee chhod de",
         "cue_english": "until the ghee separates at the sides",
         "duration": {"phrase": "jab tak ghee chhod de", "until_cue": True},
         "evidence": ev("seg_0019", 66.0, 69.4, "jab tak ghee chhod de")},
        {"id": "evt_0008", "type": "tip", "tip_original": "chalaate raho warna neeche lag jaayega",
         "tip_english": "Keep stirring, otherwise it will stick to the bottom.",
         "evidence": ev("seg_0020", 69.4, 73.0, "chalaate raho warna neeche lag jaayega")},
    ]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from pathlib import Path

    # 1. Every sample must pass
    events_file = EventsFile(video_id="gajar_ka_halwa", asr_model="small",
                             events=[CookingEvent(**e) for e in _sample_events()])
    print(f"OK: {events_file.event_count} sample events passed the schema.")
    for e in events_file.events:
        q = e.quantity.status if e.quantity else "-"
        print(f"  {e.id}  {e.type:<15} {str(e.ingredient or e.action or ''):<8} "
              f"quantity={q:<10} at {e.evidence.start}s  review={e.review.needs_review}")

    # 2. Bad events must be rejected
    print("\nChecking that bad events are rejected:")
    bad_cases = {
        "add_ingredient without ingredient": {"id": "x", "type": "add_ingredient",
                                              "quantity": {"status": "not_stated"},
                                              "evidence": {"segment_ids": ["s"], "start": 1, "end": 2, "text": "t"}},
        "end time before start time": {"id": "x", "type": "action", "action": "stir",
                                       "evidence": {"segment_ids": ["s"], "start": 5, "end": 2, "text": "t"}},
        "unknown event type 'dance'": {"id": "x", "type": "dance",
                                       "evidence": {"segment_ids": ["s"], "start": 1, "end": 2, "text": "t"}},
        "event with no evidence": {"id": "x", "type": "action", "action": "stir"},
    }
    for name, data in bad_cases.items():
        try:
            CookingEvent(**data)
            print(f"  PROBLEM: '{name}' was accepted!")
        except ValidationError as err:
            print(f"  rejected (good): {name}  ->  {err.errors()[0]['msg']}")

    # 3. Save a sample file Developer B can build the UI against
    out = Path(__file__).resolve().parents[2] / "data" / "samples" / "events_sample.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(events_file.model_dump_json(indent=2), encoding="utf-8")
    print(f"\nSample saved for Developer B: {out}")

    # 4. The LLM form, to show how small it is
    fields = list(LLMEvent.model_json_schema()["properties"])
    print(f"LLM form has {len(fields)} fields: {', '.join(fields)}")


if __name__ == "__main__":
    main()
