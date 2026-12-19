"""
Unified runner for the audio-to-recipe pipeline.

Runs all audio-branch stages in order inside output/<video_id>/:
  1. extract    : video -> audio.wav + meta.json
  2. transcribe : audio.wav -> transcript.json + transcript.txt
  3. hinglish   : transcript.json -> Roman Hinglish + transcript_roman.txt
  4. quality    : transcript.json -> ASR quality checks + quality_report.txt
  5. normalize  : transcript.json -> lexicon terms & quantities + lexicon_report.txt
  6. events     : rule events (+ optional Ollama LLM events) -> events.json + events.schema.json
  7. confidence : confidence scores + questions_for_dadi.json + confidence_report.txt
  8. recipe     : recipe.json + recipe.md

Examples:
  python -m app.audio_pipeline data/videos/my_recipe.mp4
  python -m app.audio_pipeline gajar_ka_halwa --from-stage normalize --no-llm
"""

import argparse
import json
import sys
from pathlib import Path

from app.audio.extract_audio import DEFAULT_OUTPUT_DIR, extract_audio, make_video_id
from app.audio.hinglish import add_roman_hinglish, write_roman_transcript
from app.audio.quality import add_quality_checks, write_report as write_quality_report
from app.audio.transcribe import DEFAULT_MODEL as DEFAULT_WHISPER_MODEL, save_transcript, transcribe_audio
from app.events.build_events_json import build_events_json, export_json_schema
from app.events.confidence import run_confidence
from app.events.from_lexicon import build_rule_events
from app.events.from_llm import build_llm_summary, extract_llm_events
from app.lexicon.normalize import normalize_transcript, write_report as write_lexicon_report
from app.llm.ollama_client import check_ollama, get_model_name
from app.recipe.generate import build_recipe, to_markdown

STAGES = [
    "extract",
    "transcribe",
    "hinglish",
    "quality",
    "normalize",
    "events",
    "confidence",
    "recipe",
]


def run_audio_pipeline(
    target: str,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = "hi",
    llm_model: str | None = None,
    use_llm: bool = True,
    overwrite: bool = False,
    from_stage: str | None = None,
) -> Path:
    """Execute the complete audio pipeline and return the run directory."""
    target_path = Path(target)
    is_video_file = target_path.exists() and target_path.is_file()

    if is_video_file:
        video_id = make_video_id(target_path)
    else:
        video_id = target

    run_dir = Path(output_dir) / video_id
    run_dir.mkdir(parents=True, exist_ok=True)

    if from_stage:
        start_idx = STAGES.index(from_stage)
        force_from_stage = True
    else:
        start_idx = 0
        force_from_stage = False

    def need(stage: str, marker_exists: bool) -> bool:
        idx = STAGES.index(stage)
        if idx < start_idx:
            return False
        if overwrite or (force_from_stage and idx >= start_idx):
            return True
        return not marker_exists

    # 1. Extract audio
    audio_path = run_dir / "audio.wav"
    if need("extract", audio_path.exists()):
        if not is_video_file:
            meta_file = run_dir / "meta.json"
            if meta_file.exists():
                saved_video = json.loads(meta_file.read_text(encoding="utf-8")).get("video_path")
                if saved_video and Path(saved_video).exists():
                    target_path = Path(saved_video)
                    is_video_file = True
        if not is_video_file:
            if not audio_path.exists():
                raise FileNotFoundError(
                    f"Neither video file '{target}' nor '{audio_path}' exists."
                )
        else:
            extract_audio(target_path, output_dir=output_dir, overwrite=overwrite or force_from_stage)

    # 2. Transcribe
    transcript_path = run_dir / "transcript.json"
    if need("transcribe", transcript_path.exists()):
        transcript = transcribe_audio(audio_path, model_name=whisper_model, language=language)
        save_transcript(transcript, run_dir)
    else:
        if not transcript_path.exists():
            raise FileNotFoundError(f"Missing {transcript_path}. Run from 'transcribe' or pass a video file.")
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))

    # 3. Roman Hinglish transliteration
    if need("hinglish", bool(transcript.get("has_roman_hinglish"))):
        transcript = add_roman_hinglish(transcript)
        transcript_path.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
        write_roman_transcript(transcript, run_dir / "transcript_roman.txt")

    # 4. Transcript quality checks
    if need("quality", "quality_summary" in transcript):
        transcript = add_quality_checks(transcript)
        transcript_path.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
        write_quality_report(transcript, run_dir / "quality_report.txt")

    # 5. Lexicon + Andaaz normalization
    if need("normalize", bool(transcript.get("normalized"))):
        transcript = normalize_transcript(transcript)
        transcript_path.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
        write_lexicon_report(transcript, run_dir / "lexicon_report.txt")

    # 6. Event extraction & merging
    events_path = run_dir / "events.json"
    if need("events", events_path.exists()):
        rules_file = build_rule_events(transcript, video_id)
        (run_dir / "events_rules.json").write_text(rules_file.model_dump_json(indent=2), encoding="utf-8")

        if use_llm:
            model = llm_model or get_model_name()
            check_ollama(model)
            llm_file, report, stats = extract_llm_events(
                transcript,
                video_id,
                run_dir,
                model,
                use_cache=not overwrite,
            )
            (run_dir / "events_llm.json").write_text(llm_file.model_dump_json(indent=2), encoding="utf-8")
            summary = build_llm_summary(llm_file, stats)
            (run_dir / "events_llm_report.txt").write_text("\n".join(summary + [""] + report), encoding="utf-8")

        final_events, _, _, _ = build_events_json(
            run_dir,
            video_id,
            preferred_source=None if use_llm else "events_rules.json",
        )
        events_path.write_text(final_events.model_dump_json(indent=2), encoding="utf-8")
        export_json_schema()

    # 7. Confidence scoring & Questions for Dadi
    questions_path = run_dir / "questions_for_dadi.json"
    if need("confidence", questions_path.exists()):
        run_confidence(run_dir, video_id)

    # 8. Recipe generation
    recipe_path = run_dir / "recipe.json"
    if need("recipe", recipe_path.exists()):
        recipe, _ = build_recipe(run_dir, video_id, use_llm=use_llm, model=llm_model)
        recipe_path.write_text(recipe.model_dump_json(indent=2), encoding="utf-8")
        (run_dir / "recipe.md").write_text(to_markdown(recipe), encoding="utf-8")

    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Run the complete Dadi's Recipe AI audio pipeline.")
    parser.add_argument("target", help="Video file path OR existing video_id inside output/")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--language", default="hi", help="'hi' for Hindi, or 'auto'")
    parser.add_argument("--llm-model", default=None, help="Ollama model override")
    parser.add_argument("--no-llm", action="store_true", help="Run deterministic rules + templates only (no Ollama)")
    parser.add_argument("--overwrite", action="store_true", help="Re-run all stages from scratch")
    parser.add_argument("--from-stage", choices=STAGES, default=None, help="Re-run starting from a given stage")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    language = None if args.language == "auto" else args.language
    run_dir = run_audio_pipeline(
        args.target,
        output_dir=Path(args.output_dir),
        whisper_model=args.whisper_model,
        language=language,
        llm_model=args.llm_model,
        use_llm=not args.no_llm,
        overwrite=args.overwrite,
        from_stage=args.from_stage,
    )
    print(f"Audio pipeline completed! Outputs in: {run_dir}")


if __name__ == "__main__":
    main()
