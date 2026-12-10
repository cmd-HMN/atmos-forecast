from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import requests
from dotenv import load_dotenv

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


def make_groq_llm_fn(
    model: str | None = None,
    timeout: float = 30.0,
    env_path: Path | None = None,
) -> Callable[[str], str] | None:
    if env_path is not None and env_path.is_file():
        load_dotenv(env_path)
    else:
        load_dotenv()

    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        return None

    chosen_model = (model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL).strip()

    def _call(prompt: str) -> str:
        resp = requests.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": chosen_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
            },
            timeout=timeout,
        )
        if not resp.ok:
            raise RuntimeError(
                f"Groq API error ({resp.status_code}): {resp.text[:200]}"
            )
        payload = resp.json()
        choices = payload.get("choices") or []
        if not choices:
            raise RuntimeError("Groq API returned no choices")
        content = str(choices[0].get("message", {}).get("content", "")).strip()
        if not content:
            raise RuntimeError("Groq API returned empty message content")
        return content

    return _call
