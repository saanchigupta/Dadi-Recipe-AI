
"""
Task 5.1: Connect Python to a local LLM using Ollama.
"""

import json
import os
import sys
import time

from pydantic import BaseModel

DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_HOST = "http://localhost:11434"


def get_model_name() -> str:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    return os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)


def get_client():
    import ollama
    return ollama.Client(host=os.getenv("OLLAMA_HOST", OLLAMA_HOST))


def check_ollama(model: str) -> None:
    try:
        installed = [m.model for m in get_client().list().models]
    except Exception:
        sys.exit(
            "ERROR: Cannot reach Ollama. Open the Ollama app and try again."
        )

    if not any(name == model or name.startswith(model + ":") for name in installed):
        sys.exit(
            f"ERROR: Model '{model}' is not downloaded. "
            f"Run: ollama pull {model}\n"
            f"Installed models: {installed or 'none'}"
        )


def ask_json(
    system_prompt: str,
    user_prompt: str,
    schema: type[BaseModel],
    model: str | None = None,
    retries: int = 1,
) -> dict:
    model = model or get_model_name()
    client = get_client()
    last_error = None

    for attempt in range(retries + 1):
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format=schema.model_json_schema(),
            options={"temperature": 0},
            keep_alive="10m",
        )

        answer_text = response.message.content

        try:
            return schema.model_validate_json(answer_text).model_dump()
        except Exception as err:
            last_error = err
            print(
                f"  (attempt {attempt + 1}: answer did not match "
                "the schema, retrying)"
            )

    raise ValueError(
        f"Model answer did not match the schema: {last_error}\n"
        f"Answer was: {answer_text}"
    )


class _TestAnswer(BaseModel):
    ingredient_english: str
    action_english: str
    is_cooking_instruction: bool


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    model = get_model_name()
    print(f"Checking Ollama and model '{model}' ...")
    check_ollama(model)

    line = "ab do chammach ghee daalo"
    print(f'Asking the model about: "{line}"')
    print("(The first answer may be slow while the model loads into RAM.)")

    start = time.time()

    answer = ask_json(
        system_prompt="You read Hinglish cooking speech and answer only in JSON.",
        user_prompt=f"Line: {line}\nWhat ingredient and what action is in this line?",
        schema=_TestAnswer,
        model=model,
    )

    print(f"\nAnswer ({time.time() - start:.1f} s):")
    print(json.dumps(answer, indent=2))
    print("\nOllama works! Ready for Task 5.2.")


if __name__ == "__main__":
    main()
