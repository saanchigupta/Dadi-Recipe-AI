
"""
Task 3.3: Quality checks on the transcript.

This file identifies unsure words, repeated lines,
and suspicious text without deleting or changing anything.
"""

import argparse
import json
import re
import sys
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

LOW_WORD_PROB = 0.5
LOW_AVG_LOGPROB = -1.0
HIGH_NO_SPEECH = 0.6
HIGH_COMPRESSION = 2.4
MAX_CHARS_PER_SEC = 25
REPEAT_LOOKBACK = 3

HALLUCINATION_PHRASES = [
    "thanks for watching", "thank you for watching", "subscribe",
    "like and share", "like share", "bell icon", "सब्सक्राइब",
    "लाइक", "शेयर", "चैनल को", "देखने के लिए धन्यवाद",
    "subtitles by", "amara.org",
]


def _normalise(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def _compression_ratio(text: str) -> float:
    data = text.encode("utf-8")
    if not data:
        return 0.0
    return round(len(data) / len(zlib.compress(data)), 2)


def check_segment(seg: dict, previous_texts: list) -> dict:
    reasons = []
    text = seg.get("text", "")
    norm = _normalise(text)
    duration = max(seg["end"] - seg["start"], 0.01)

    words = seg.get("words", [])

    unsure_words = [
        {
            "word": w["word"],
            "word_roman": w.get("word_roman", w["word"]),
            "start": w["start"],
            "probability": w["probability"],
        }
        for w in words
        if w.get("probability", 1.0) < LOW_WORD_PROB
    ]

    if unsure_words:
        reasons.append(f"{len(unsure_words)} unsure word(s)")

    mean_word_prob = (
        round(sum(w["probability"] for w in words) / len(words), 3)
        if words else None
    )

    if seg.get("avg_logprob", 0) < LOW_AVG_LOGPROB:
        reasons.append("low overall confidence")

    if seg.get("no_speech_prob", 0) > HIGH_NO_SPEECH:
        reasons.append("may be silence or noise")

    is_repeat = len(norm.split()) >= 3 and norm in previous_texts

    if is_repeat:
        reasons.append("repeats an earlier line")

    ratio = _compression_ratio(text)

    if ratio > HIGH_COMPRESSION:
        reasons.append("repetitive text inside the line")

    chars_per_sec = round(len(norm.replace(" ", "")) / duration, 1)

    if chars_per_sec > MAX_CHARS_PER_SEC:
        reasons.append("too much text for the time")

    roman = seg.get("text_roman", "").lower()

    found = [
        p for p in HALLUCINATION_PHRASES
        if p in text.lower() or p in roman
    ]

    if found:
        reasons.append(
            f"looks like an invented YouTube phrase ({found[0]})"
        )

    serious = (
        is_repeat
        or ratio > HIGH_COMPRESSION
        or chars_per_sec > MAX_CHARS_PER_SEC
        or bool(found)
        or (
            seg.get("no_speech_prob", 0) > HIGH_NO_SPEECH
            and seg.get("avg_logprob", 0) < -0.5
        )
    )

    if serious:
        status = "suspicious"
    elif reasons:
        status = "check"
    else:
        status = "ok"

    return {
        "status": status,
        "reasons": reasons,
        "mean_word_prob": mean_word_prob,
        "unsure_words": unsure_words,
        "compression_ratio": ratio,
        "chars_per_sec": chars_per_sec,
    }


def add_quality_checks(transcript: dict) -> dict:
    recent = []
    counts = {"ok": 0, "check": 0, "suspicious": 0}

    for seg in transcript["segments"]:
        seg["quality"] = check_segment(seg, recent)
        counts[seg["quality"]["status"]] += 1

        recent = (
            recent + [_normalise(seg.get("text", ""))]
        )[-REPEAT_LOOKBACK:]

    transcript["quality_summary"] = {
        **counts,
        "total": len(transcript["segments"]),
        "unsure_word_count": sum(
            len(s["quality"]["unsure_words"])
            for s in transcript["segments"]
        ),
        "thresholds": {
            "low_word_prob": LOW_WORD_PROB,
            "low_avg_logprob": LOW_AVG_LOGPROB,
            "high_no_speech": HIGH_NO_SPEECH,
            "high_compression": HIGH_COMPRESSION,
            "max_chars_per_sec": MAX_CHARS_PER_SEC,
        },
    }

    return transcript


def write_report(transcript: dict, path: Path) -> None:
    from app.audio.transcribe import format_time

    summary = transcript["quality_summary"]

    lines = [
        f"Segments: {summary['total']} | "
        f"ok: {summary['ok']} | "
        f"check: {summary['check']} | "
        f"suspicious: {summary['suspicious']}",
        f"Unsure words in total: {summary['unsure_word_count']}",
        "",
    ]

    for seg in transcript["segments"]:
        quality = seg["quality"]

        if quality["status"] == "ok":
            continue

        lines.append(
            f"[{quality['status'].upper()}] "
            f"[{format_time(seg['start'])}] "
            f"{seg.get('text_roman', seg['text'])}"
        )

        lines.append(
            f"    reasons: {'; '.join(quality['reasons'])}"
        )

        if quality["unsure_words"]:
            shown = ", ".join(
                f"{w['word_roman']} ({w['probability']})"
                for w in quality["unsure_words"]
            )
            lines.append(f"    unsure words: {shown}")

    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Add quality checks to transcript.json"
    )

    parser.add_argument(
        "video_id",
        help="Folder name inside output/, e.g. gajar_ka_halwa"
    )

    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR)
    )

    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run_dir = Path(args.output_dir) / args.video_id
    json_path = run_dir / "transcript.json"

    if not json_path.exists():
        sys.exit(
            f"ERROR: {json_path} not found. Run Task 2.2 first."
        )

    transcript = json.loads(
        json_path.read_text(encoding="utf-8")
    )

    if not transcript.get("has_roman_hinglish"):
        print(
            "Note: Roman Hinglish not found. "
            "Run Task 3.2 first for nicer reports."
        )

    transcript = add_quality_checks(transcript)

    json_path.write_text(
        json.dumps(transcript, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    report_path = run_dir / "quality_report.txt"
    write_report(transcript, report_path)

    summary = transcript["quality_summary"]

    print("Done! Quality checks added.")
    print(f"  Segments total : {summary['total']}")
    print(f"  OK             : {summary['ok']}")
    print(f"  Check          : {summary['check']}")
    print(f"  Suspicious     : {summary['suspicious']}")
    print(f"  Unsure words   : {summary['unsure_word_count']}")
    print(f"  Updated : {json_path}")
    print(f"  Report  : {report_path}")


if __name__ == "__main__":
    main()
