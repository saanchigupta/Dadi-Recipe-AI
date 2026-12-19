"""
Task 9.2: The local Ollama model, wrapped for AWS Strands Agents.

Strands is the "agent loop": it sends our question + the list of tools to
the model, runs whatever tool the model asks for, sends the result back,
and repeats until the model gives a final answer.
We run it on the SAME local Qwen model as Tasks 5-8. Rs 0, no AWS account.
"""

import os

from strands.models.ollama import OllamaModel

from app.llm.ollama_client import OLLAMA_HOST, check_ollama, get_model_name


def make_model(model: str | None = None) -> OllamaModel:
    model = model or get_model_name()
    check_ollama(model)                       # clear message if Ollama is off
    return OllamaModel(
        host=os.getenv("OLLAMA_HOST", OLLAMA_HOST),
        model_id=model,
        temperature=0,                        # same answer every time
        keep_alive="10m",
    )