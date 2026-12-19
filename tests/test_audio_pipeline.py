import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from app.audio.hinglish import add_roman_hinglish, to_roman
from app.audio.quality import add_quality_checks
from app.audio_pipeline import run_audio_pipeline
from app.events.build_events_json import build_events_json
from app.events.confidence import find_questions, run_confidence, score_event
from app.events.from_lexicon import build_rule_events, detect_moisture_cue, parse_durations
from app.events.from_llm import LLM_ONLY_REASON, SYSTEM_PROMPT, convert_llm_event, merge_segment, tokens_of
from app.lexicon.lexicon import check_lexicon, load_lexicon
from app.lexicon.normalize import build_matchers, normalize_transcript
from app.recipe.generate import build_ingredients, build_recipe, check_llm_text, group_steps, to_markdown
from app.schemas.events import CookingEvent, EventsFile
from app.schemas.recipe import Recipe


def _make_transcript(lines: list[str], probs: list[float] | None = None) -> dict:
    segments = []
    for i, text in enumerate(lines):
        word_prob = probs[i] if probs else 0.9
        words = [
            {
                "word": w,
                "start": round(i * 5.0 + idx * 0.3, 2),
                "end": round(i * 5.0 + idx * 0.3 + 0.25, 2),
                "probability": word_prob,
            }
            for idx, w in enumerate(text.split())
        ]
        segments.append(
            {
                "id": f"seg_{i:04d}",
                "start": round(i * 5.0, 2),
                "end": round(i * 5.0 + 4.0, 2),
                "text": text,
                "avg_logprob": -0.3,
                "no_speech_prob": 0.01,
                "words": words,
            }
        )
    t = {"model": "large-v3-turbo", "segments": segments}
    t = add_roman_hinglish(t)
    t = add_quality_checks(t)
    t = normalize_transcript(t)
    return t


class TestLexiconAndNormalization(unittest.TestCase):
    def test_lexicon_integrity(self):
        lex = load_lexicon()
        self.assertEqual(check_lexicon(lex), [])

    def test_transliteration_mixed_script(self):
        roman = to_roman("दो चम्मच ghee डालो और 2 minute पकाओ")
        self.assertIn("ghee", roman)
        self.assertIn("minute", roman)
        self.assertIn("daal", roman.lower())

    def test_quality_checks_flag_low_prob_and_hallucination(self):
        t = add_roman_hinglish(
            {
                "segments": [
                    {
                        "id": "seg_0000",
                        "start": 0.0,
                        "end": 3.0,
                        "text": "दो चम्मच तेल डालो",
                        "avg_logprob": -0.2,
                        "no_speech_prob": 0.01,
                        "words": [
                            {"word": "दो", "start": 0.0, "end": 0.5, "probability": 0.9},
                            {"word": "तेल", "start": 0.6, "end": 1.0, "probability": 0.3},
                        ],
                    },
                    {
                        "id": "seg_0001",
                        "start": 3.0,
                        "end": 6.0,
                        "text": "thanks for watching please subscribe",
                        "avg_logprob": -0.2,
                        "no_speech_prob": 0.01,
                        "words": [],
                    },
                ]
            }
        )
        checked = add_quality_checks(t)
        self.assertEqual(checked["segments"][0]["quality"]["status"], "check")
        self.assertEqual(checked["segments"][1]["quality"]["status"], "suspicious")

    def test_time_units_excluded_from_ingredient_quantities_and_range_unit_supported(self):
        t = _make_transcript([
            "2-3 chammach tel daalo aur 3-4 minute bhoono",
            "1-2 lent jeera bhoono",
        ])
        q0 = t["segments"][0]["quantities"]
        self.assertEqual(len(q0), 1)
        self.assertEqual(q0[0]["ingredient"], "oil")
        self.assertEqual(q0[0]["min"], 10.0)
        self.assertEqual(q0[0]["max"], 45.0)
        self.assertEqual(q0[0]["range_unit"], "ml")

        q1 = t["segments"][1]["quantities"]
        self.assertEqual(q1, [])

    def test_hyphenated_time_range_parsed(self):
        lex = load_lexicon()
        durations = parse_durations("2-3 minute bhuno aur 10 se 15 minat pakaao", lex["andaaz"]["numbers"])
        self.assertEqual(len(durations), 2)
        self.assertEqual((durations[0]["min_minutes"], durations[0]["max_minutes"]), (2.0, 3.0))
        self.assertEqual((durations[1]["min_minutes"], durations[1]["max_minutes"]), (10.0, 15.0))


class TestEventsGroundingAndMerging(unittest.TestCase):
    def test_system_prompt_is_recipe_generic(self):
        self.assertNotIn("gaajar kaa halva", SYSTEM_PROMPT.lower())
        self.assertNotIn("gajar ka halwa", SYSTEM_PROMPT.lower())

    def test_generic_sabzi_rule_events_and_moisture_cue(self):
        t = _make_transcript([
            "namaste doston aaj sirf 10 minute mein aloo tamatar ki sabzi banaaenge",
            "aadha kilo aloo dhokar cheel lenge aur kaat lenge",
            "do chammach tel daalo aur madhyam aanch par jeera 2-3 minute bhuno",
            "is mein se paani bilkul khushk ho jaane tak pakaao",
        ])
        ef = build_rule_events(t, "aloo_sabzi")
        types_and_details = [(e.type, e.ingredient or e.action or (e.heat.level if e.heat else None) or e.cue_english or e.duration.phrase) for e in ef.events]

        # Intro time claim is ignored
        self.assertFalse(any(e.evidence.segment_ids == ["seg_0000"] for e in ef.events))
        # Prep line produces actions, not add_ingredient
        prep_events = [e for e in ef.events if e.evidence.segment_ids == ["seg_0001"]]
        self.assertTrue(all(e.type == "action" for e in prep_events))
        # Medium heat + timing + moisture cue detected generically
        self.assertIn(("heat", "medium"), types_and_details)
        self.assertIn(("timing", "2-3 minute"), types_and_details)
        self.assertIn(("doneness_cue", "until the excess moisture has evaporated"), types_and_details)

    def test_llm_cook_water_moisture_cue_cleaned(self):
        lex = load_lexicon()
        matchers = build_matchers(lex["lookup"])
        t = _make_transcript(["is mein se paani bilkul khushk ho jaane tak pakaao"])
        seg = t["segments"][0]
        evt, why = convert_llm_event(
            {"type": "action", "action": "cook", "ingredient": "water", "evidence_words": "paani khushk ho jaane tak pakaao"},
            seg, lex, matchers, tokens_of(seg["text_roman"]), {"cook"},
        )
        self.assertIsNone(why)
        self.assertEqual(evt["type"], "action")
        self.assertIsNone(evt.get("ingredient"))

        cue_evt, cue_why = convert_llm_event(
            {"type": "doneness_cue", "cue_phrase": "paani bilkul khushk ho jaane tak", "evidence_words": "paani bilkul khushk ho jaane tak"},
            seg, lex, matchers, tokens_of(seg["text_roman"]), {"cook"},
        )
        self.assertIsNone(cue_why)
        self.assertEqual(cue_evt["cue_english"], "until the excess moisture has evaporated")

    def test_build_events_json_clears_stale_llm_only_reason_on_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "dal_tadka"
            run_dir.mkdir(parents=True)
            base_ev = {
                "segment_ids": ["seg_0001"],
                "start": 5.0,
                "end": 8.0,
                "text": "tel mein jeera daalo",
                "text_roman": "tel mein jeera daalo",
                "asr_status": "ok",
                "min_word_prob": 0.9,
            }
            e1 = CookingEvent(
                id="evt_0001",
                type="add_ingredient",
                ingredient="cumin",
                action="add",
                quantity={"status": "not_stated"},
                evidence=base_ev,
                review={"needs_review": True, "reasons": ["quantity not stated"], "sources": ["rules"]},
                found_by=["rules"],
            )
            e2 = CookingEvent(
                id="evt_0002",
                type="add_ingredient",
                ingredient="cumin",
                action="add",
                quantity={"status": "not_stated"},
                evidence={**base_ev, "segment_ids": ["seg_0002"], "start": 9.0, "end": 12.0, "text": "jeera daal do", "text_roman": "jeera daal do"},
                review={"needs_review": True, "reasons": [LLM_ONLY_REASON], "sources": ["llm"]},
                found_by=["llm"],
            )
            ef = EventsFile(video_id="dal_tadka", events=[e1, e2])
            (run_dir / "events_llm.json").write_text(ef.model_dump_json(indent=2), encoding="utf-8")

            merged_file, _, before, joined = build_events_json(run_dir, "dal_tadka")
            self.assertEqual(before, 2)
            self.assertEqual(joined, 1)
            self.assertEqual(merged_file.event_count, 1)
            joined_evt = merged_file.events[0]
            self.assertEqual(joined_evt.found_by, ["llm", "rules"])
            self.assertNotIn(LLM_ONLY_REASON, joined_evt.review.reasons)


class TestConfidenceAndRecipeGeneration(unittest.TestCase):
    def test_confidence_reason_penalties_match_llm_reasons(self):
        evt = CookingEvent(
            id="evt_0001",
            type="add_ingredient",
            ingredient="onion",
            action="add",
            quantity={"status": "not_stated", "phrase": "thoda sa"},
            evidence={"segment_ids": ["seg_0001"], "start": 5.0, "end": 8.0, "text": "pyaaz daalo", "text_roman": "pyaaz daalo", "asr_status": "ok", "min_word_prob": 0.9},
            review={
                "needs_review": True,
                "reasons": [
                    "amount 'abc' occurs in the line but Task 4 did not normalize it: please review",
                    "LLM linked '1 cup' to onion, but word order links it to water: amount removed",
                ],
                "sources": ["llm"],
            },
            found_by=["rules", "llm"],
        )
        conf = score_event(evt)
        joined_reasons = " | ".join(conf.reasons)
        self.assertIn("amount could not be converted", joined_reasons)
        self.assertIn("disagreed on ingredient", joined_reasons)
        self.assertLess(conf.score, 0.80)

    def test_questions_skip_water_used_only_for_evaporation(self):
        t = _make_transcript([
            "2 chammach tel daalo aur jeera bhuno",
            "is mein se paani bilkul khushk ho jaane tak pakaao",
        ])
        ef = build_rule_events(t, "test_dish")
        for e in ef.events:
            e.confidence = score_event(e)
        qs = find_questions(ef, t)
        self.assertFalse(any(q.kind == "mentioned_not_used" and "water" in q.question.lower() for q in qs))

    def test_group_steps_merges_overlapping_segment_ids(self):
        ev1 = CookingEvent(
            id="evt_0001",
            type="add_ingredient",
            ingredient="potato",
            action="add",
            quantity={"status": "not_stated"},
            evidence={"segment_ids": ["seg_0002", "seg_0003"], "start": 10.0, "end": 16.0, "text": "a / b", "text_roman": "a / b"},
            found_by=["rules", "llm"],
        )
        ev2 = CookingEvent(
            id="evt_0002",
            type="add_ingredient",
            ingredient="water",
            action="add",
            quantity={"status": "stated", "phrase": "ek katori", "number": 1, "unit": "katori", "range_unit": "ml", "min": 150, "max": 200, "beginner": "1 katori (about 2/3 to 3/4 cup), 150 to 200 ml"},
            evidence={"segment_ids": ["seg_0002"], "start": 10.0, "end": 13.0, "text": "a", "text_roman": "a"},
            found_by=["rules", "llm"],
        )
        ev3 = CookingEvent(
            id="evt_0003",
            type="doneness_cue",
            cue="soft ho jaaye",
            cue_english="until soft / cooked through",
            duration={"phrase": "soft ho jaaye", "until_cue": True},
            evidence={"segment_ids": ["seg_0003"], "start": 13.0, "end": 16.0, "text": "b", "text_roman": "b"},
            found_by=["rules", "llm"],
        )
        steps = group_steps([ev1, ev2, ev3])
        self.assertEqual(len(steps), 1)
        self.assertEqual([e.id for e in steps[0]], ["evt_0001", "evt_0002", "evt_0003"])

    def test_check_llm_text_rejects_hinglish_echo_and_bad_cues(self):
        lex = load_lexicon()
        facts = {
            "adds": [("sugar", "ek katori (1 katori, 150 to 200 ml)")],
            "actions": [],
            "heat": None,
            "duration": None,
            "cue": None,
            "cue_original": None,
            "tips": [],
            "ingredients": ["sugar"],
        }
        dadi_words = ["ek katori bar kaa cheeni shaamil karenge"]
        prompt = "FACTS:\n- add sugar: ek katori (1 katori, 150 to 200 ml)\nDadi's words: " + dadi_words[0]

        # Should reject echoing raw Hinglish words
        err_echo = check_llm_text(
            "Add Sugar Ek Katori Add sugar and include ek katori bar kaa cheeni shaamil karenge.",
            facts, prompt, lex, dadi_words=dadi_words,
        )
        self.assertIsNotNone(err_echo)

        # Should reject prompt '=' artifact
        err_eq = check_llm_text(
            "Add Sugar Add sugar: amount ek katori = 1 katori, 150 to 200 ml.",
            facts, prompt, lex, dadi_words=dadi_words,
        )
        self.assertIsNotNone(err_eq)

        # Should accept clean English
        ok = check_llm_text(
            "Add Sugar Add 1 katori (150 to 200 ml) of sugar to the pan.",
            facts, prompt, lex, dadi_words=dadi_words,
        )
        self.assertIsNone(ok)

    def test_check_llm_text_requires_non_stopword_in_cue_and_action_ingredient(self):
        lex = load_lexicon()
        facts = {
            "adds": [],
            "actions": ["wash the potato"],
            "heat": None,
            "duration": None,
            "cue": "until golden brown",
            "cue_original": "sunehra",
            "tips": [],
            "ingredients": ["potato"],
        }
        prompt = "FACTS:\n- action: wash the potato\n- done when: until golden brown\nDadi's words: aaloo dho lo"

        # 'until' alone must NOT satisfy 'until golden brown'
        err_cue = check_llm_text("Wash Potato Wash the potato until ready.", facts, prompt, lex)
        self.assertEqual(err_cue, "the doneness cue is missing")

        # Missing action ingredient must be caught
        err_ing = check_llm_text("Wash Well Wash until golden brown.", facts, prompt, lex)
        self.assertEqual(err_ing, "ingredient 'potato' is missing")

        # Valid instruction passes
        self.assertIsNone(
            check_llm_text("Wash Potato Rinse the potato until golden brown.", facts, prompt, lex)
        )

    def test_end_to_end_audio_pipeline_on_generic_dal_tadka(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            video_id = "dal_tadka"
            run_dir = out_dir / video_id
            run_dir.mkdir(parents=True)
            (run_dir / "audio.wav").write_bytes(b"RIFF")
            (run_dir / "meta.json").write_text(json.dumps({"duration_s": 30.0}), encoding="utf-8")

            raw_transcript = {
                "audio_path": str(run_dir / "audio.wav"),
                "model": "large-v3-turbo",
                "language": "hi",
                "language_probability": 0.99,
                "audio_duration_s": 30.0,
                "processing_time_s": 1.0,
                "segment_count": 3,
                "segments": [
                    {
                        "id": "seg_0000",
                        "start": 2.0,
                        "end": 6.0,
                        "text": "दो चम्मच घी डालो",
                        "avg_logprob": -0.2,
                        "no_speech_prob": 0.01,
                        "words": [
                            {"word": "दो", "start": 2.0, "end": 2.4, "probability": 0.95},
                            {"word": "चम्मच", "start": 2.5, "end": 3.0, "probability": 0.95},
                            {"word": "घी", "start": 3.1, "end": 3.5, "probability": 0.95},
                            {"word": "डालो", "start": 3.6, "end": 4.2, "probability": 0.95},
                        ],
                    },
                    {
                        "id": "seg_0001",
                        "start": 6.5,
                        "end": 12.0,
                        "text": "धीमी आंच पर एक चम्मच जीरा डालकर भूनो",
                        "avg_logprob": -0.2,
                        "no_speech_prob": 0.01,
                        "words": [],
                    },
                    {
                        "id": "seg_0002",
                        "start": 12.5,
                        "end": 18.0,
                        "text": "इसमें से पानी सूख जाने तक पकाओ",
                        "avg_logprob": -0.2,
                        "no_speech_prob": 0.01,
                        "words": [],
                    },
                ],
            }
            (run_dir / "transcript.json").write_text(json.dumps(raw_transcript, ensure_ascii=False), encoding="utf-8")

            run_audio_pipeline(video_id, output_dir=out_dir, use_llm=False, from_stage="hinglish")

            recipe_json = json.loads((run_dir / "recipe.json").read_text(encoding="utf-8"))
            md = (run_dir / "recipe.md").read_text(encoding="utf-8")
            ing_names = [i["name"] for i in recipe_json["ingredients"]]

            self.assertIn("ghee", ing_names)
            self.assertIn("cumin", ing_names)
            self.assertNotIn("water", ing_names)
            self.assertGreaterEqual(len(recipe_json["steps"]), 2)
            self.assertTrue(any(s.get("doneness_cue") for s in recipe_json["steps"]))
            self.assertIn("Dal Tadka", md)

    def test_recipe_schema_rejects_bad_step_order_or_times(self):
        with self.assertRaises(ValidationError):
            Recipe(
                video_id="dal_tadka",
                title="Dal Tadka",
                ingredients=[],
                steps=[
                    {
                        "number": 2,
                        "title": "Heat oil",
                        "instruction": "Heat the oil.",
                        "written_by": "template",
                        "dadi_words": ["tel garam karo"],
                        "start_s": 5.0,
                        "end_s": 3.0,
                        "confidence": "high",
                        "event_ids": ["evt_0001"],
                        "segment_ids": ["seg_0000"],
                    }
                ],
            )


if __name__ == "__main__":
    unittest.main()
