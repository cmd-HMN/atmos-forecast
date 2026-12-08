from __future__ import annotations

from pathlib import Path
from typing import Any


def load_prompt(prompt_path: Path) -> str:
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def call_llm_with_fallback(
    agent_name: str,
    prompt: str,
    fallback_text: str,
    provider: str = "groq",
    model_name: str | None = None,
) -> dict[str, Any]:
    # TODO: Wire Groq API client with timeout/retries, automatic fallback_text on failure, and `log_agent_call()`.
    raise NotImplementedError(
        f"call_llm_with_fallback pending LLM provider wiring (agent={agent_name}, provider={provider}, model={model_name})"
    )
