from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.common.ledger import log_agent_call
from tools.common.schemas import AgentCallRecord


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
    llm_fn: Callable[[str], str] | None = None,
    ledger_dir: Path | None = None,
    log_call: bool = True,
) -> dict[str, Any]:
    start = time.perf_counter()
    used_fallback = True
    status = "fallback"
    error = ""
    text = fallback_text

    if llm_fn is not None:
        try:
            response = llm_fn(prompt)
            if isinstance(response, str) and response.strip():
                text = response.strip()
                used_fallback = False
                status = "ok"
            else:
                error = "Empty LLM response"
        except (RuntimeError, ValueError, TimeoutError, OSError) as exc:
            error = f"{type(exc).__name__}: {exc}"

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    record = AgentCallRecord(
        time_utc=datetime.now(UTC).isoformat(),
        agent_name=agent_name,
        provider=provider if not used_fallback else f"{provider}:fallback",
        prompt=prompt,
        response=text,
        latency_ms=latency_ms,
        status=status,
        error=error,
    )
    if log_call:
        log_agent_call(record, base_dir=ledger_dir)

    return {
        "text": text,
        "used_fallback": used_fallback,
        "provider": provider,
        "model_name": model_name,
        "status": status,
        "latency_ms": latency_ms,
        "error": error,
    }
