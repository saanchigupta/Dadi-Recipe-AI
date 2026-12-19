"""
Task 9.4: "Ask Grandma": chat with the recipe video.

The agent answers cooking questions ONLY from what Dadi said. It uses the
tools search_transcript, get_recipe, scale_recipe and get_tips, and must
cite the video time like [00:19.0]. If Dadi never talked about it, it must
say "Dadi didn't cover this in the video."

After the model answers, OUR CODE checks the citations: every time it
quotes must be a time that a tool really returned. Invented times are
reported, and an answer with no real citation gets a warning.

Run:
  python -m app.agents.ask_grandma gajar_ka_halwa                    (chat; type 'exit' to stop)
  python -m app.agents.ask_grandma gajar_ka_halwa -q "How much milk?"
  python -m app.agents.ask_grandma gajar_ka_halwa --demo             (5 test questions)
"""

import argparse
import re
import sys
import time
from pathlib import Path

from strands import Agent

from app.agents import data
from app.agents.model import make_model
from app.agents.tools import make_tools

NOT_COVERED = "Dadi didn't cover this in the video."

SYSTEM_PROMPT = f"""You help a beginner cook a recipe from Dadi's (grandmother's) cooking video.
Rules:
1. ALWAYS call a tool before answering. Use get_recipe for "how much" questions and
   for steps, search_transcript for what Dadi said about a word, scale_recipe to make more or less, get_tips for tips.
2. Answer ONLY with facts from the tool results. Never invent amounts, times or ingredients.
3. Cite the video time for every fact, copied exactly from the tool result, like [00:19.0].
4. If the tools do not answer the question, reply exactly: "{NOT_COVERED}"
   You may then add ONE short general suggestion that starts with "General tip (not from Dadi):".
5. If an amount says "not stated" or "ask Dadi", say "Dadi did not say the amount" and
   cite the time she adds that ingredient. Do not guess the amount.
6. Do not translate Dadi's Hindi yourself. Use the English given by get_recipe or
   get_tips (tips like "ghabraana nahin" = "Don't worry").
7. Keep answers short: 2 to 5 simple English sentences. Hindi words in brackets are welcome."""

CITE_RE = re.compile(r"(\d\d:\d\d\.\d)")
# honest "I don't know" answers: Dadi didn't cover it / did not say the amount
NOT_COVERED_RE = re.compile(r"did ?n[o']t (cover|say|mention)|not stated", re.IGNORECASE)


def make_grandma(video_id: str, model=None) -> tuple[Agent, list]:
    tools, log = make_tools(video_id)
    agent = Agent(
        model=model or make_model(),
        tools=[tools[n] for n in ("search_transcript", "get_recipe", "scale_recipe", "get_tips")],
        system_prompt=SYSTEM_PROMPT,
        callback_handler=None,          # do not print the model's words while it thinks
    )
    return agent, log


def check_answer(answer: str, log: list) -> dict:
    """Compare the times quoted in the answer with the times the tools returned."""
    known = {t for call in log for t in call["times"]}
    cited = list(dict.fromkeys(CITE_RE.findall(answer)))
    bad = [t for t in cited if t not in known]
    if bad:
        status = "bad_citation"
    elif cited:
        status = "cited"
    elif NOT_COVERED_RE.search(answer):
        status = "not_covered"
    else:
        status = "no_citation"
    return {"status": status, "cited": cited, "invented_times": bad,
            "tools_used": [c["tool"] for c in log]}


def amount_corrections(video_id: str, answer: str) -> list[str]:
    """
    Safety net: if the answer says Dadi did not give an amount, but recipe.json
    HAS a stated amount for an ingredient named in that sentence, return the
    real amount (with its time) so we can correct the model.
    """
    fixes = []
    for sentence in re.split(r"(?<=[.!?\n])\s*", answer):
        if not NOT_COVERED_RE.search(sentence):
            continue
        for ing in data.load_recipe(video_id)["ingredients"]:
            stated = any(a.get("status") == "stated" for a in ing.get("amounts", []))
            if stated and re.search(rf"\b{re.escape(ing['name'])}\b", sentence, re.IGNORECASE):
                fixes.append(f"{ing['name']} = {ing['amount_text']} "
                             f"[{data.format_time(ing['first_time_s'])}]")
    return list(dict.fromkeys(fixes))


def ask(agent: Agent, log: list, question: str, video_id: str) -> dict:
    log.clear()
    start = time.time()
    answer = str(agent(question)).strip()
    fixes = amount_corrections(video_id, answer)
    if fixes:
        answer += "\n(CORRECTION from the recipe: Dadi DID say " + "; ".join(fixes) + ")"
    extra = [{"tool": "amount_correction", "times": CITE_RE.findall(" ".join(fixes))}] if fixes else []
    check = check_answer(answer, log + extra)
    check["corrected"] = bool(fixes)
    if check["status"] == "bad_citation":
        answer += f"\n(WARNING: time(s) {', '.join(check['invented_times'])} were not found in the video.)"
    elif check["status"] == "no_citation":
        answer += "\n(WARNING: no video time was cited, so this may not be what Dadi said.)"
    return {"question": question, "answer": answer, "seconds": round(time.time() - start, 1), **check}


def show(result: dict) -> str:
    return (f"Q: {result['question']}\nA: {result['answer']}\n"
            f"   [check: {result['status']} | tools: {', '.join(result['tools_used']) or 'none'}"
            f" | {result['seconds']} s]\n")


DEMO_QUESTIONS = [
    "How much milk do I need?",
    "When do I add the sugar, and what happens after?",
    "I want to make double. How much of each ingredient?",
    "How much khoya should I add?",
    "Can I use a pressure cooker for this?",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Grandma about the recipe video")
    parser.add_argument("video_id")
    parser.add_argument("-q", "--question")
    parser.add_argument("--demo", action="store_true", help="ask 5 fixed test questions")
    parser.add_argument("--model")
    args = parser.parse_args()

    model = make_model(args.model)
    if args.question or args.demo:
        out = []
        for q in ([args.question] if args.question else DEMO_QUESTIONS):
            agent, log = make_grandma(args.video_id, model)   # fresh memory per test question
            text = show(ask(agent, log, q, args.video_id))
            print(text)
            out.append(text)
        if args.demo:
            path = Path("output") / args.video_id / "ask_grandma_test.txt"
            path.write_text("\n".join(out), encoding="utf-8")
            print(f"Saved: {path}")
        return

    agent, log = make_grandma(args.video_id, model)          # one chat keeps its memory
    print("Ask Dadi's recipe anything (type 'exit' to stop).")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", ""}:
            break
        print(show(ask(agent, log, q, args.video_id)))
    sys.exit(0)


if __name__ == "__main__":
    main()