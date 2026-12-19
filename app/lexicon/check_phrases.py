
"""
Task 11.1 self-check: does Task 4 understand how Indian home cooks say amounts?

No Ollama, no video needed.
Run: python -m app.lexicon.check_phrases
"""

import sys

from app.events.check_grounding import make_transcript
from app.events.from_lexicon import parse_durations
from app.lexicon.lexicon import load_lexicon


AMOUNTS = {
    "ek chutki hing daalo":          ("a pinch", "asafoetida", False),
    "chutki bhar haldi":             ("a pinch", "turmeric", False),
    "aadha kilo gajar":              ("500 g", "carrot", False),
    "pauna kilo aloo":               ("750 g", "potato", False),
    "sawa kilo aata":                ("1250 g", "wheat flour", False),
    "paune do kilo gajar":           ("1750 g", "carrot", False),
    "sava do kilo aata":             ("2250 g", "wheat flour", False),
    "saadhe teen katori doodh":      ("525 to 700 ml", "milk", False),
    "ek mutthi kaju":                ("a handful", "cashew", False),
    "do mutthi chawal":              ("120 to 240 ml", "rice", False),
    "ek chamach ghee":               ("5 to 15 ml", "ghee", False),
    "do chammach ghee":              ("10 to 30 ml", "ghee", False),
    "bada chamach tel":              ("1 tablespoon", "oil", False),
    "chhota chamach jeera":          ("1 teaspoon", "cumin", False),
    "ek katori besan":               ("150 to 200 ml", "gram flour", False),
    "aadhi katori sooji":            ("75 to 100 ml", "semolina", False),
    "glass bhar doodh":              ("200 to 250 ml", "milk", False),
    "thoda sa namak daalo":          ("a small amount", "salt", True),
    "thodi si cheeni daalo":         ("a small amount", "sugar", True),
    "thoda zyada ghee daalo":        ("a little more", "ghee", True),
    "thodi aur cheeni":              ("a little more", "sugar", True),
    "halka sa namak":                ("a very small amount", "salt", True),
    "andaaze se namak":              ("by eye", "salt", True),
    "zarurat ke hisaab se paani":    ("as needed", "water", True),
    "jitna chahiye utna namak":      ("as needed", "salt", True),
    "swad anusar namak":             ("to taste", "salt", True),
}

TERMS = {
    "achhe se bhun lena": ("action", "roast"),
    "jab tak tel chhod de": ("doneness_cue", "ghee separates"),
    "halka golden hone tak bhuno": ("doneness_cue", "light golden"),
}

DURATIONS = {
    "15 minute tak pakaao": 15.0,
    "dedh minute": 1.5,
    "pauna ghanta": 45.0,
    "paune do ghante": 105.0,
    "saadhe paanch minute": 5.5,
    "sava das minute": 10.25,
}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    results = []

    def check(name, ok, got=""):
        results.append(ok)
        status = "PASS" if ok else "FAIL"
        print(f"{status}  {name}" + ("" if ok else f"   got: {got}"))

    # Test quantities and cooking terms
    lines = list(AMOUNTS) + list(TERMS)
    segs = make_transcript(lines)["segments"]

    for seg, line in zip(segs, lines):
        if line in AMOUNTS:
            want_text, want_ing, want_vague = AMOUNTS[line]
            quantities = seg.get("quantities", [])

            q = quantities[0] if quantities else {}

            ok = (
                len(quantities) == 1
                and want_text in (q.get("beginner") or "")
                and q.get("ingredient") == want_ing
                and q.get("vague") == want_vague
            )

            check(
                f"{line:<30} -> {want_text}, {want_ing}",
                ok,
                [
                    (x.get("phrase"), x.get("beginner"), x.get("ingredient"))
                    for x in quantities
                ],
            )

        else:
            want = TERMS[line]
            found = [
                (t["type"], t["name"])
                for t in seg.get("terms", [])
            ]

            check(
                f"{line:<30} -> {want[1]} ({want[0]})",
                want in found,
                found,
            )

    # Test cooking durations.
    numbers = load_lexicon()["andaaz"]["numbers"]

    for phrase, expected_minutes in DURATIONS.items():
        durations = parse_durations(phrase, numbers)

        # Local implementation returns a list of duration dictionaries.
        if isinstance(durations, dict):
            durations = [durations]
        elif durations is None:
            durations = []

        matched = next(
            (
                item for item in durations
                if isinstance(item, dict)
                and item.get("min_minutes") == expected_minutes
            ),
            None,
        )

        check(
            f"{phrase:<30} -> {expected_minutes:g} min",
            matched is not None,
            durations,
        )

    passed = sum(results)
    total = len(results)

    print(f"\n{passed}/{total} phrase checks passed")

    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
