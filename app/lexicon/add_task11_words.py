"""
Task 11.1: add the missing Hinglish words to the Task 4 lexicon files. Run once.

Adds (and changes nothing else):
  andaaz.json  numbers        "pauna", "pauni" (= 3/4), and "saadhe" (+1/2, only before a number)
  andaaz.json  vague_amounts  "a little more" (thoda zyada, thodi aur ...)
                              "a light amount" (halka sa, halki si ...)
                              "jitna chahiye utna" added to "as needed"
  cooking_lexicon.json        actions/roast: "bhun lena", "bhun lo", "bhun" ...
                              doneness_cues: "light golden" (halka golden, halka sunehra ...)

Safe to run twice: words already there are skipped. A .bak copy of each file is saved first.

Run:  python -m app.lexicon.add_task11_words
Then: python -m app.lexicon.lexicon        (must say "No problems found")
"""

import json
import shutil
from pathlib import Path

LEX_DIR = Path(__file__).resolve().parents[2] / "data" / "lexicon"

ANDAAZ_NUMBERS_VARIANTS = {"three quarter": ["pauna", "pauni"]}
ANDAAZ_NEW_NUMBERS = {
    "and a half": {"variants": ["saadhe", "sadhe", "saade"], "value": 0.5, "compound_only": True},
}
ANDAAZ_NEW_VAGUE = {
    "a little more": {"variants": ["thoda zyada", "thoda jyada", "thodi zyada", "thoda aur", "thodi aur", "thoda sa aur"],
                      "meaning": "a little more", "needs_question": True},
    "a light amount": {"variants": ["halka sa", "halki si", "halka saa", "halki see"],
                       "meaning": "a very small amount, a light sprinkle", "needs_question": True},
}
ANDAAZ_VAGUE_VARIANTS = {"as needed": ["jitna chahiye utna", "jitna chahiye utna hi"]}
COOKING_ACTION_VARIANTS = {"roast": ["bhun lena", "bhun lo", "bhun le", "bhun do", "bhun"]}
COOKING_NEW_CUES = {
    "light golden": {"english": "until light golden (just starting to colour, not dark brown)",
                     "variants": ["halka golden", "halki golden", "halka sunehra", "halka sunahra", "halka brown"]},
}


def add_variants(section: dict, wanted: dict, log: list, where: str) -> None:
    for name, words in wanted.items():
        if name not in section:
            log.append(f"  SKIPPED {where}/{name}: entry not found in your file")
            continue
        have = section[name].setdefault("variants", [])
        new = [w for w in words if w not in have]
        have.extend(new)
        log.append(f"  {where}/{name}: added {new}" if new else f"  {where}/{name}: already there")


def add_entries(section: dict, wanted: dict, log: list, where: str) -> None:
    for name, entry in wanted.items():
        if name in section:
            log.append(f"  {where}/{name}: already there")
        else:
            section[name] = entry
            log.append(f"  {where}/{name}: added")


def update(path: Path, change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    shutil.copy(path, path.with_suffix(".json.bak"))
    log: list = []
    change(data, log)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path.name} (backup: {path.with_suffix('.json.bak').name})")
    print("\n".join(log))


def main():
    def andaaz(d, log):
        add_variants(d["numbers"], ANDAAZ_NUMBERS_VARIANTS, log, "numbers")
        add_entries(d["numbers"], ANDAAZ_NEW_NUMBERS, log, "numbers")
        add_entries(d["vague_amounts"], ANDAAZ_NEW_VAGUE, log, "vague_amounts")
        add_variants(d["vague_amounts"], ANDAAZ_VAGUE_VARIANTS, log, "vague_amounts")

    def cooking(d, log):
        add_variants(d["actions"], COOKING_ACTION_VARIANTS, log, "actions")
        add_entries(d["doneness_cues"], COOKING_NEW_CUES, log, "doneness_cues")

    update(LEX_DIR / "andaaz.json", andaaz)
    update(LEX_DIR / "cooking_lexicon.json", cooking)
    print("\nDone. Next: python -m app.lexicon.lexicon")


if __name__ == "__main__":
    main()
