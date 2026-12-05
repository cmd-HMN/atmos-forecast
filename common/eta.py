import time
from collections.abc import Iterator
from contextlib import contextmanager

from rich.console import Console

from common.logging import console as default_console


class ETATracker:
    def __init__(self, total_steps: int, console: Console | None = None) -> None:
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        self.total_steps = total_steps
        self.completed_steps = 0
        self.start_time = time.monotonic()
        self.console = console or default_console

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_time

    def eta_seconds(self) -> float | None:
        if self.completed_steps <= 0:
            return None
        remaining = max(0, self.total_steps - self.completed_steps)
        avg = self.elapsed_seconds() / self.completed_steps
        return avg * remaining

    def format_duration(self, seconds: float | None) -> str:
        if seconds is None:
            return "--"
        secs = max(0, int(round(seconds)))
        mins, rem = divmod(secs, 60)
        return f"{mins}m {rem:02d}s" if mins else f"{rem}s"

    def status_label(self, label: str) -> str:
        step_idx = min(self.completed_steps + 1, self.total_steps)
        eta_txt = self.format_duration(self.eta_seconds())
        return f"[bold green][{step_idx}/{self.total_steps} | ETA {eta_txt}] {label}"

    @contextmanager
    def step(self, label: str) -> Iterator[None]:
        with self.console.status(self.status_label(label)):
            yield
        self.completed_steps += 1
