
"""
Task 2.2: Transcribe Dadi's audio with faster-whisper.

Reads output/<video_id>/audio.wav and saves:
    transcript.json
    transcript.txt
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

DEFAULT_MODEL = "large-v3-turbo"

COOKING_PROMPT = (
    "Dadi ki rasoi. Tadka, bhunao, ubaalna, dheemi aanch, madhyam aanch, tez aanch. "
    "Ghee, tel, doodh, paani, cheeni, namak, haldi, jeera, hing, mirch, dhania, "
    "garam masala, elaichi, adrak, lehsun, pyaaz, tamatar, aloo, dal, chawal, "
    "thoda sa, chutki bhar, ek katori, ek chammach, swaad anusaar."
)


def format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes:02d}:{seconds - minutes * 60:04.1f}"


def load_model(model_name: str = DEFAULT_MODEL):
    from faster_whisper import WhisperModel

    print(f"Loading Whisper model '{model_name}' on CPU (int8)...")
    print("The first time, this downloads the model. Please be patient.")
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def transcribe_audio(audio_path, model_name=DEFAULT_MODEL, language="hi", model=None) -> dict:
    audio_path = Path(audio_path).resolve()

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}. Run Task 1 first.")

    if model is None:
        model = load_model(model_name)

    print(f"Transcribing {audio_path.name} ...")
    start_clock = time.time()

    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        task="transcribe",
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        initial_prompt=COOKING_PROMPT,
        condition_on_previous_text=False,
    )

    segments = []

    for i, seg in enumerate(segments_iter):
        words = [
            {
                "word": w.word.strip(),
                "start": round(w.start, 2),
                "end": round(w.end, 2),
                "probability": round(w.probability, 3),
            }
            for w in (seg.words or [])
        ]

        segment = {
            "id": f"seg_{i:04d}",
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": seg.text.strip(),
            "avg_logprob": round(seg.avg_logprob, 3),
            "no_speech_prob": round(seg.no_speech_prob, 3),
            "words": words,
        }

        segments.append(segment)

        print(
            f"  [{format_time(segment['start'])} -> "
            f"{format_time(segment['end'])}] {segment['text']}"
        )

    seconds_taken = round(time.time() - start_clock, 1)

    return {
        "audio_path": str(audio_path),
        "model": model_name,
        "language": info.language,
        "language_probability": round(info.language_probability, 3),
        "audio_duration_s": round(info.duration, 2),
        "processing_time_s": seconds_taken,
        "segment_count": len(segments),
        "segments": segments,
    }


def save_transcript(transcript: dict, run_dir: Path) -> tuple:
    json_path = run_dir / "transcript.json"
    txt_path = run_dir / "transcript.txt"

    json_path.write_text(
        json.dumps(transcript, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        f"Model: {transcript['model']} | Language: {transcript['language']} "
        f"({transcript['language_probability']}) | Audio: {transcript['audio_duration_s']} s",
        "",
    ]

    for seg in transcript["segments"]:
        lines.append(
            f"[{format_time(seg['start'])} -> {format_time(seg['end'])}] {seg['text']}"
        )

    txt_path.write_text("\n".join(lines), encoding="utf-8")

    return json_path, txt_path


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe a video's audio.wav with faster-whisper."
    )
    parser.add_argument("video_id", help="Folder name inside output/, e.g. gajar_ka_halwa")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="small, medium, large-v3-turbo ...")
    parser.add_argument("--language", default="hi", help="'hi' for Hindi, or 'auto' to let Whisper guess")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))

    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run_dir = Path(args.output_dir) / args.video_id
    language = None if args.language == "auto" else args.language

    transcript = transcribe_audio(run_dir / "audio.wav", args.model, language)
    json_path, txt_path = save_transcript(transcript, run_dir)

    speed = transcript["audio_duration_s"] / max(transcript["processing_time_s"], 0.1)

    print("\nDone! Transcript saved.")
    print(f"  Model          : {transcript['model']}")
    print(f"  Language       : {transcript['language']} (confidence {transcript['language_probability']})")
    print(f"  Segments       : {transcript['segment_count']}")
    print(f"  Audio length   : {transcript['audio_duration_s']} s")
    print(f"  Time taken     : {transcript['processing_time_s']} s ({speed:.1f}x real time)")
    print(f"  JSON (for code): {json_path}")
    print(f"  Text (to read) : {txt_path}")


if __name__ == "__main__":
    main()
