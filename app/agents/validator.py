"""
Task 9.5: Validator agent: re-checks the events we are NOT sure about.

For every event whose confidence is "medium" or "low" (Task 7), a Strands
agent looks at the evidence again. Tools it may use:
  search_transcript  - does Dadi say this word anywhere else?
  get_frames / ask_vision - look at the video (Developer B; "not available" for now)

It answers one of:
  confirmed  - the event is right as written
  corrected  - Dadi clearly said a different ingredient
  needs_dadi - cannot be sure: ask Dadi

Then OUR CODE applies safety rules (the model cannot skip them):
  1. A word Whisper was unsure about (mis-hearing, probability < 0.5,
     'suspicious' line) cannot be "confirmed" from the same audio.
     Only vision can confirm it, otherwise -> needs_dadi.
  2. A correction must be a real lexicon ingredient AND that ingredient must
     actually be heard in the same line. Otherwise -> needs_dadi.
  3. If the model fails or answers nonsense -> needs_dadi.

events.json is NOT changed. Results go to validation.json + validation_report.txt.

Run:
  python -m app.agents.validator gajar_ka_halwa
  python -m app.agents.validator gajar_ka_halwa --event evt_0021     (one event)
  python -m app.agents.validator gajar_ka_halwa --limit 3
"""

import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from strands import Agent

from app.agents import data
from app.agents.model import make_model
from app.agents.tools import make_tools, vision_available
from app.lexicon.lexicon import load_lexicon
from app.lexicon.normalize import spelling_key
from app.llm.ollama_client import get_model_name
from app.schemas.validation import AgentVerdict, ValidationFile, ValidationResult

UNSURE_WORD_PROB = 0.5           # same limit as Task 3.3 (LOW_WORD_PROB)
AUDIO_DOUBT_MARKERS = ("known mis-hearing", "Whisper unsure", "fuzzy")

SYSTEM_PROMPT = """You re-check ONE cooking event that was extracted from Dadi's (grandmother's)
Hindi/Hinglish cooking video. The event may be wrong because speech recognition can mis-hear words.
The DICTIONARY gives the meaning of the Hindi cooking words in the line. Trust it:
e.g. leetar = litre (a unit), maava = khoya, kaajoo = cashew, baadaam = almond.
Steps:
1. Read the event, the line it came from, and the dictionary.
2. Ask: does the line (with the dictionary) clearly say what the event says?
   Tips and cues are in Hindi: check the meaning, not the exact English words.
3. Only if useful, call a tool: search_transcript (does Dadi say it elsewhere?)
   or get_frames + ask_vision (look at the video), if those tools are given.
4. Decide:
   confirmed  = the evidence clearly supports the event as written.
   corrected  = the lines clearly say a DIFFERENT ingredient; give it in corrected_ingredient.
   needs_dadi = the evidence is unclear, a word may be mis-heard, or you are guessing.
Never guess. When in doubt choose needs_dadi. Quote the words or times you used in reason."""


def audio_doubts(event: dict) -> list[str]:
    """Reasons why the AUDIO itself is unreliable for this event."""
    ev, reasons = event["evidence"], []
    if ev.get("min_word_prob") is not None and ev["min_word_prob"] < UNSURE_WORD_PROB:
        reasons.append(f"Whisper word probability {ev['min_word_prob']}")
    if ev.get("asr_status") == "suspicious":
        reasons.append("transcript line marked suspicious")
    for r in event["review"]["reasons"]:
        if any(m in r for m in AUDIO_DOUBT_MARKERS):
            reasons.append(r)
    return list(dict.fromkeys(reasons))


def heard_nearby(video_id: str, event: dict, ingredient: str) -> bool:
    """Is `ingredient` (any spelling, not mis-hearings) said in the SAME line as the event?"""
    entry = load_lexicon()["cooking"]["ingredients"].get(ingredient)
    if not entry:
        return False
    variant_keys = {" ".join(spelling_key(w) for w in v.lower().split())
                    for v in [ingredient] + entry.get("variants", [])}
    ev = event["evidence"]
    for line in data.lines_between(video_id, ev["start"], ev["end"]):
        if line["segment_id"] not in ev["segment_ids"]:
            continue
        words = " ".join(spelling_key(w) for w in re.findall(r"[a-z]+", line["text_roman"].lower()))
        if any(re.search(rf"\b{re.escape(k)}\b", words) for k in variant_keys):
            return True
    return False


def apply_guards(video_id: str, event: dict, verdict: AgentVerdict | None,
                 log: list) -> tuple[str, str | None, str | None]:
    """Return (final_verdict, corrected_ingredient, guard_note)."""
    if verdict is None:
        return "needs_dadi", None, "the model gave no usable answer"
    used_vision = any(c["tool"] == "ask_vision" for c in log) and vision_available()

    if verdict.verdict == "confirmed":
        doubts = audio_doubts(event)
        if doubts and not used_vision:
            return "needs_dadi", None, ("cannot confirm from audio alone (" + "; ".join(doubts)
                                        + "); needs vision or Dadi")
        return "confirmed", None, None

    if verdict.verdict == "corrected":
        new = (verdict.corrected_ingredient or "").strip().lower()
        if new not in load_lexicon()["cooking"]["ingredients"]:
            return "needs_dadi", None, f"correction '{new}' is not a known ingredient"
        if new == event.get("ingredient"):
            return "needs_dadi", None, "the 'correction' is the same ingredient"
        if not heard_nearby(video_id, event, new) and not used_vision:
            return "needs_dadi", None, f"'{new}' is not heard in this line"
        return "corrected", new, None

    return "needs_dadi", None, None


def build_prompt(video_id: str, event: dict) -> str:
    ev = event["evidence"]
    around = data.lines_between(video_id, ev["start"] - 8, ev["end"] + 8)
    lines = "\n".join(f"{l['time']} {l['text_roman']}  (transcript {l['asr_status']})" for l in around)
    return (f"EVENT TO CHECK:\n{data.event_summary(event)}\n\n"
            f"DICTIONARY:\n{data.dictionary_for(video_id, ev['segment_ids'])}\n\n"
            f"LINES AROUND IT:\n{lines}\n\n"
            f"Video time window: {ev['start']} to {ev['end']} seconds.")


def questions_by_event(video_id: str) -> dict[str, list[str]]:
    path = data.OUTPUT_ROOT / video_id / "questions_for_dadi.json"
    if not path.exists():
        return {}
    out: dict[str, list[str]] = {}
    for q in json.loads(path.read_text(encoding="utf-8"))["questions"]:
        for eid in q["event_ids"]:
            out.setdefault(eid, []).append(q["question"])
    return out


def validate_event(video_id: str, event: dict, model, questions: dict) -> ValidationResult:
    tools, log = make_tools(video_id)
    names = ["search_transcript"] + (["get_frames", "ask_vision"] if vision_available() else [])
    agent = Agent(model=model, tools=[tools[n] for n in names],
                  system_prompt=SYSTEM_PROMPT, callback_handler=None)
    start = time.time()
    verdict = None
    prompt = build_prompt(video_id, event)
    for attempt in range(2):            # the small model sometimes forgets the answer format
        try:
            verdict = agent(prompt, structured_output_model=AgentVerdict).structured_output
            break
        except Exception as err:        # model broke the format or Ollama failed
            print(f"   ! {event['id']} attempt {attempt + 1}: {str(err)[:90]}")
            prompt = "Give your final verdict now, in the required format."
    final, corrected, note = apply_guards(video_id, event, verdict, log)
    return ValidationResult(
        event_id=event["id"], type=event["type"], time_s=event["evidence"]["start"],
        heard=event["evidence"]["text_roman"],
        before_level=event["confidence"]["level"], before_score=event["confidence"]["score"],
        agent_verdict=verdict.verdict if verdict else None, verdict=final,
        corrected_ingredient=corrected,
        reason=verdict.reason if verdict else "no answer",
        guard_note=note,
        tools_used=[c["tool"] for c in log],
        used_vision=any(c["tool"] == "ask_vision" for c in log) and vision_available(),
        open_questions=questions.get(event["id"], []),
        seconds=round(time.time() - start, 1),
    )


def write_report(vf: ValidationFile, path: Path) -> None:
    lines = [f"VALIDATION REPORT: {vf.video_id}", f"model: {vf.llm_model}",
             f"vision available: {vf.vision_available}",
             f"events checked: {vf.checked_count}   " + "   ".join(f"{k}: {v}" for k, v in vf.counts.items()), ""]
    for r in vf.results:
        lines.append(f"{r.event_id} [{data.format_time(r.time_s)}] {r.type} "
                     f"({r.before_level} {r.before_score}) -> {r.verdict.upper()}"
                     + (f" ({r.corrected_ingredient})" if r.corrected_ingredient else ""))
        lines.append(f"   heard: {r.heard}")
        lines.append(f"   model said: {r.agent_verdict}: {r.reason}")
        if r.guard_note:
            lines.append(f"   safety rule: {r.guard_note}")
        for q in r.open_questions:
            lines.append(f"   still ask Dadi: {q}")
        lines.append(f"   tools: {', '.join(r.tools_used) or 'none'} | {r.seconds} s")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(video_id: str, only: str | None = None, limit: int | None = None, model_name: str | None = None):
    events = data.load_events(video_id)["events"]
    todo = [e for e in events if e["confidence"]["level"] != "high"]
    if only:
        todo = [e for e in events if e["id"] == only]
    if limit:
        todo = todo[:limit]
    print(f"Checking {len(todo)} event(s) that are not high confidence "
          f"(vision {'ON' if vision_available() else 'not available yet'})")
    model, questions, results = make_model(model_name), questions_by_event(video_id), []
    for i, e in enumerate(todo, 1):
        r = validate_event(video_id, e, model, questions)
        print(f"[{i}/{len(todo)}] {r.event_id} {r.type:<15} {r.before_level:<6} -> {r.verdict}"
              + (f" ({r.corrected_ingredient})" if r.corrected_ingredient else "")
              + (f"   [model said {r.agent_verdict}]" if r.agent_verdict != r.verdict else "")
              + f"  {r.seconds} s")
        results.append(r)

    vf = ValidationFile(video_id=video_id, llm_model=model_name or get_model_name(),
                        vision_available=vision_available(),
                        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        checked_count=len(results),
                        counts=dict(Counter(r.verdict for r in results)), results=results)
    out_dir = data.OUTPUT_ROOT / video_id
    (out_dir / "validation.json").write_text(vf.model_dump_json(indent=2), encoding="utf-8")
    write_report(vf, out_dir / "validation_report.txt")
    print(f"\nResult: {vf.counts}")
    print(f"Saved: {out_dir / 'validation.json'}\nSaved: {out_dir / 'validation_report.txt'}")
    return vf


def main() -> None:
    p = argparse.ArgumentParser(description="Re-check medium/low confidence events with a Strands agent")
    p.add_argument("video_id")
    p.add_argument("--event", help="check only this event id, e.g. evt_0021")
    p.add_argument("--limit", type=int)
    p.add_argument("--model")
    p.add_argument("--vision", action="store_true", help="let the agent look at video frames (Task 10)")  # Task 10
    a = p.parse_args()
    if a.vision:                                          # Task 10
        from app.vision.backend import enable_vision      # Task 10
        enable_vision()                                   # Task 10
    run(a.video_id, a.event, a.limit, a.model)


if __name__ == "__main__":
    main()