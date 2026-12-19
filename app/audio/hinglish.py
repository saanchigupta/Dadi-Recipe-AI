
"""
Task 3.2: Add Roman Hinglish next to the Devanagari text.

Converts Devanagari Hindi into Roman Hinglish while keeping
English words and the original transcript unchanged.
"""

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee",
    "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e",
    "ऐ": "ai", "ओ": "o", "औ": "au", "ऍ": "e", "ऑ": "o",
}

MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u",
    "ू": "oo", "ृ": "ri", "े": "e", "ै": "ai",
    "ो": "o", "ौ": "au", "ॅ": "e", "ॉ": "o",
}

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z",
    "फ़": "f", "ड़": "d", "ढ़": "dh", "य़": "y",
}

NUKTA = "़"
VIRAMA = "्"

OTHER_MARKS = {
    "ं": "n",
    "ँ": "n",
    "ः": "h",
    "।": ".",
    "॥": ".",
}

DIGITS = {d: str(i) for i, d in enumerate("०१२३४५६७८९")}
DEVANAGARI_WORD = re.compile(r"[ऀ-ॿ]+")


def _split_into_units(word: str) -> list:
    units = []
    i = 0

    while i < len(word):
        ch = word[i]

        if (
            i + 1 < len(word)
            and word[i + 1] == NUKTA
            and (ch + NUKTA) in CONSONANTS
        ):
            units.append(("C", CONSONANTS[ch + NUKTA]))
            i += 2
            continue

        if ch in CONSONANTS:
            units.append(("C", CONSONANTS[ch]))
        elif ch in MATRAS:
            units.append(("V", MATRAS[ch]))
        elif ch in VOWELS:
            units.append(("V", VOWELS[ch]))
        elif ch == VIRAMA:
            units.append(("X", ""))
        elif ch in OTHER_MARKS:
            units.append(("M", OTHER_MARKS[ch]))
        elif ch in DIGITS:
            units.append(("M", DIGITS[ch]))

        i += 1

    return units


def _word_to_roman(word: str) -> str:
    units = _split_into_units(word)
    full = []

    for idx, (kind, value) in enumerate(units):
        full.append([kind, value])

        if kind == "C":
            nxt = units[idx + 1][0] if idx + 1 < len(units) else None
            if nxt not in ("V", "X"):
                full.append(["S", "a"])

    syllable_count = sum(1 for k, _ in full if k in ("V", "S"))

    for pos in range(len(full) - 1, -1, -1):
        if full[pos][0] != "S":
            continue

        is_last = all(k == "M" for k, _ in full[pos + 1:])

        if is_last:
            if syllable_count > 1:
                full[pos] = ["D", ""]
            continue

        before_ok = (
            pos >= 2
            and full[pos - 1][0] == "C"
            and full[pos - 2][0] in ("V", "S", "M")
        )

        after_ok = (
            pos + 2 < len(full)
            and full[pos + 1][0] == "C"
            and full[pos + 2][0] in ("V", "S")
        )

        if before_ok and after_ok:
            full[pos] = ["D", ""]

    vowel_positions = [
        i for i, (k, _) in enumerate(full) if k in ("V", "S")
    ]

    if vowel_positions:
        last = vowel_positions[-1]

        if all(k == "M" for k, _ in full[last + 1:]):
            if full[last][1] == "aa" and len(vowel_positions) > 1:
                full[last][1] = "a"
            elif full[last][1] == "ee" and len(vowel_positions) > 1:
                full[last][1] = "i"

    return "".join(value for _, value in full)


def to_roman(text: str) -> str:
    """Convert Devanagari words; leave Roman words unchanged."""
    return DEVANAGARI_WORD.sub(
        lambda m: _word_to_roman(m.group(0)), text
    )


def add_roman_hinglish(transcript: dict) -> dict:
    """Add Roman Hinglish to every segment and word."""
    for seg in transcript["segments"]:
        seg["text_roman"] = to_roman(seg["text"])

        for word in seg.get("words", []):
            word["word_roman"] = to_roman(word["word"])

    transcript["has_roman_hinglish"] = True
    return transcript


def write_roman_transcript(transcript: dict, path: Path) -> None:
    from app.audio.transcribe import format_time

    lines = []
    for seg in transcript["segments"]:
        lines.append(
            f"[{format_time(seg['start'])} -> "
            f"{format_time(seg['end'])}] {seg['text_roman']}"
        )
        lines.append(f"{'':21}{seg['text']}")

    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Add Roman Hinglish to transcript.json"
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

    transcript = add_roman_hinglish(transcript)

    json_path.write_text(
        json.dumps(transcript, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    txt_path = run_dir / "transcript_roman.txt"
    write_roman_transcript(transcript, txt_path)

    print("First 5 lines (Roman | original):")

    for seg in transcript["segments"][:5]:
        print(f"  {seg['text_roman']}  |  {seg['text']}")

    print(
        f"\nDone! Added Roman Hinglish to "
        f"{len(transcript['segments'])} segments."
    )
    print(f"  Updated : {json_path}")
    print(f"  Readable: {txt_path}")


if __name__ == "__main__":
    main()
