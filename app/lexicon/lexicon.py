
"""
Task 4.1: Load and validate the cooking lexicon and Andaaz table.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEXICON_DIR = PROJECT_ROOT / "data" / "lexicon"

COOKING_FILE = LEXICON_DIR / "cooking_lexicon.json"
ANDAAZ_FILE = LEXICON_DIR / "andaaz.json"

SECTIONS = [
    ("cooking", "ingredients", "ingredient"),
    ("cooking", "actions", "action"),
    ("cooking", "doneness_cues", "doneness_cue"),
    ("andaaz", "units", "unit"),
    ("andaaz", "numbers", "number"),
    ("andaaz", "vague_amounts", "vague_amount"),
]


def _read_json(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Check the file location.")

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        sys.exit(
            f"ERROR: {path.name} is not valid JSON.\n"
            f"Line {err.lineno}, column {err.colno}: {err.msg}"
        )


def check_lexicon(files: dict) -> list:
    """Return a list of problems found in the lexicon."""
    problems = []
    seen = {}

    for file_key, section, term_type in SECTIONS:
        entries = files[file_key].get(section, {})

        if not entries:
            problems.append(f"Section '{section}' is empty or missing.")

        for name, entry in entries.items():
            variants = entry.get("variants", [])

            if not variants:
                problems.append(f"{section}/{name}: has no variants.")

            for variant in variants:
                key = (term_type, variant.lower().strip())

                if key in seen and seen[key] != name:
                    problems.append(
                        f"{section}: '{variant}' is used by both "
                        f"'{seen[key]}' and '{name}'."
                    )

                seen[key] = name

            for unit in ("ml", "g", "cm"):
                low = entry.get(f"min_{unit}")
                high = entry.get(f"max_{unit}")

                if low is not None and high is not None and low > high:
                    problems.append(
                        f"{section}/{name}: min_{unit} is bigger than max_{unit}."
                    )

    return problems


@lru_cache(maxsize=1)
def load_lexicon() -> dict:
    """Load both JSON files and build a spelling-to-meaning lookup."""

    files = {
        "cooking": _read_json(COOKING_FILE),
        "andaaz": _read_json(ANDAAZ_FILE),
    }

    lookup = {}

    for file_key, section, term_type in SECTIONS:
        for name, entry in files[file_key].get(section, {}).items():

            # Include normal variants and known uncertain variants.
            all_variants = (
                [(v, False) for v in entry.get("variants", [])]
                + [(v, True) for v in entry.get("uncertain_variants", [])]
            )

            for variant, uncertain in all_variants:
                spelling = variant.lower().strip()

                lookup.setdefault(spelling, [])

                match = {"type": term_type, "name": name}

                if uncertain:
                    match["uncertain"] = True

                if match not in lookup[spelling]:
                    lookup[spelling].append(match)

    return {
        **files,
        "lookup": lookup,
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    lex = load_lexicon()
    problems = check_lexicon(lex)

    print("Lexicon loaded.")

    for file_key, section, _ in SECTIONS:
        count = len(lex[file_key].get(section, {}))
        print(f"  {section:<14}: {count} entries")

    print(f"  spellings     : {len(lex['lookup'])} in the lookup table")

    print("\nQuick test lookups:")

    test_words = [
        "gaajar",
        "ilaaychi",
        "chutki bhar",
        "katori",
        "thora saa",
        "bhuno",
        "ghee chhod de",
        "pizza",
    ]

    for word in test_words:
        found = lex["lookup"].get(word)
        print(f"  {word:<14} -> {found if found else 'not in lexicon'}")

    if problems:
        print(f"\n{len(problems)} problem(s) found:")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print("\nNo problems found. The lexicon is ready.")


if __name__ == "__main__":
    main()
