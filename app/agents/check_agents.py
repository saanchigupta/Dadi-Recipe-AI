"""
Task 9.6: Self-tests for the agents' SAFETY RULES. No Ollama needed.

These prove our code (not the model) stops wrong answers:
  * the validator cannot "confirm" a mis-heard word from audio alone
  * the validator cannot "correct" to an ingredient nobody said
  * Ask Grandma's invented timestamps are caught
  * scaling never invents amounts and flags spices/sugar

Run:  python -m app.agents.check_agents gajar_ka_halwa
"""

import sys

from app.agents import data
from app.agents.ask_grandma import amount_corrections, check_answer
from app.agents.tools import make_tools, set_vision_backend
from app.agents.validator import apply_guards, audio_doubts
from app.schemas.validation import AgentVerdict


def main() -> None:
    vid = sys.argv[1] if len(sys.argv) > 1 else "gajar_ka_halwa"
    events = {e["id"]: e for e in data.load_events(vid)["events"]}
    by_ing = {e.get("ingredient"): e for e in events.values() if e["type"] == "add_ingredient"}
    dry, milk = by_ing["dry fruits"], by_ing["milk"]
    V = lambda v, ing=None: AgentVerdict(verdict=v, corrected_ingredient=ing, reason="test")
    results = []

    def check(name, got, want):
        ok = got == want
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   got {got!r}, want {want!r}"))

    # --- validator guards
    check("mis-heard 'draapshuts' cannot be confirmed from audio",
          apply_guards(vid, dry, V("confirmed"), [])[0], "needs_dadi")
    clean = next(e for e in by_ing.values() if not audio_doubts(e))
    check(f"clear line ({clean['ingredient']}) can be confirmed",
          apply_guards(vid, clean, V("confirmed"), [])[0], "confirmed")
    check("unsure 'doodh' line (prob 0.259) cannot be confirmed from audio",
          apply_guards(vid, milk, V("confirmed"), [])[0], "needs_dadi")
    check("correction to an ingredient not said nearby is refused",
          apply_guards(vid, dry, V("corrected", "raisin"), [])[0], "needs_dadi")
    check("correction to a made-up ingredient is refused",
          apply_guards(vid, dry, V("corrected", "magic nuts"), [])[0], "needs_dadi")
    check("correction to an ingredient said only in the NEXT line is refused",
          apply_guards(vid, dry, V("corrected", "cashew"), [])[0], "needs_dadi")
    check("correction to an ingredient said in the same line is allowed",
          apply_guards(vid, dry, V("corrected", "khoya"), [])[:2], ("corrected", "khoya"))
    check("model failure becomes needs_dadi",
          apply_guards(vid, milk, None, [])[0], "needs_dadi")

    set_vision_backend(lambda v, a, b: ["frame_0055.jpg"], lambda f, q: "yes, raisins and almonds")
    log = [{"tool": "ask_vision", "args": {}, "times": []}]
    check("with vision, the mis-heard item can be confirmed",
          apply_guards(vid, dry, V("confirmed"), log)[0], "confirmed")
    tools, tlog = make_tools(vid)
    check("vision plug-in reaches the tool",
          tools["ask_vision"](frame="frame_0055.jpg", question="what?"), "VISION: yes, raisins and almonds")
    set_vision_backend(None, None)
    check("vision stub says not available",
          "not available" in make_tools(vid)[0]["get_frames"](t_start=1.0, t_end=2.0), True)

    # --- Ask Grandma checks
    log = [{"tool": "search_transcript", "times": ["00:32.0", "00:38.0"]}]
    check("real citation passes", check_answer("500 ml [00:32.0]", log)["status"], "cited")
    check("invented citation caught", check_answer("500 ml [03:10.0]", log)["status"], "bad_citation")
    check("uncited answer flagged", check_answer("Use 500 ml.", log)["status"], "no_citation")
    check("honest not-covered accepted",
          check_answer("Dadi didn't cover this in the video.", [])["status"], "not_covered")
    check("wrong 'amount not said' for milk is corrected",
          bool(amount_corrections(vid, "Dadi did not say the amount of milk.")), True)
    check("true 'amount not said' for khoya is left alone",
          amount_corrections(vid, "Dadi did not say the amount of khoya."), [])

    # --- scaling
    s = data.scale_recipe(vid, 2)
    check("milk (aadha kilaas, 100 to 125 ml) doubles to 200 to 250 ml", "milk: about 200 to 250 ml" in s, True)
    check("sugar is 'adjust to taste'", "sugar:" in s and "ADJUST TO TASTE" in s.split("sugar:")[1].split("\n")[0], True)
    check("unknown khoya amount stays unknown", "khoya: not stated" in s, True)
    check("silly factor refused", data.scale_recipe(vid, 100).startswith("Please"), True)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()