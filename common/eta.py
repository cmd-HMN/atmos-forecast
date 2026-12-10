import math
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import TracebackType
from typing import Any, Self

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from common.logging import console as default_console


class ETATracker:
    def __init__(
        self,
        total_steps: int,
        console: Console | None = None,
        use_rich: bool = True,
        refresh_interval: float = 0.5,
        transient: bool = False,
    ) -> None:
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        self.total_steps = total_steps
        self.completed_steps = 0
        self.start_time = time.monotonic()
        self.console = console or default_console
        self.use_rich = use_rich
        self.refresh_interval = refresh_interval
        self.transient = transient
        self._progress: Progress | None = None
        self._task_id: Any = None

    def __enter__(self) -> Self:
        if self.use_rich:
            self._progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold green]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TextColumn("ETA"),
                TimeRemainingColumn(),
                console=self.console,
                transient=self.transient,
            )
            self._progress.start()
            self._task_id = self._progress.add_task(
                "Starting...", total=self.total_steps
            )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._progress is not None:
            self._progress.stop()
            self._progress = None
            self._task_id = None

    def set_total(self, total_steps: int) -> None:
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        self.total_steps = total_steps
        if self._progress is not None and self._task_id is not None:
            self._progress.update(self._task_id, total=total_steps)

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_time

    def eta_seconds(self) -> float | None:
        if self.completed_steps <= 0:
            return None
        remaining = max(0, self.total_steps - self.completed_steps)
        if remaining == 0:
            return 0.0
        avg = self.elapsed_seconds() / self.completed_steps
        return avg * remaining

    def format_duration(self, seconds: float | None) -> str:
        if seconds is None:
            return "--"
        if seconds <= 0.0:
            return "0s"
        if seconds < 1.0:
            return "<1s"
        secs = math.ceil(seconds)
        mins, rem = divmod(secs, 60)
        return f"{mins}m {rem:02d}s" if mins else f"{rem}s"

    def status_label(self, label: str) -> str:
        step_idx = min(self.completed_steps + 1, self.total_steps)
        elapsed_txt = self.format_duration(self.elapsed_seconds())
        eta_txt = self.format_duration(self.eta_seconds())
        return f"[{step_idx}/{self.total_steps} | elapsed {elapsed_txt} | ETA {eta_txt}] {label}"

    @contextmanager
    def step(self, label: str) -> Iterator[None]:
        if self.use_rich and self._progress is not None and self._task_id is not None:
            self._progress.update(self._task_id, description=label)
            yield
            self.completed_steps += 1
            self._progress.advance(self._task_id, 1)
            return

        if not self.use_rich:
            sys.stdout.write(self.status_label(label) + "\n")
            sys.stdout.flush()
            yield
            self.completed_steps += 1
            return

        with self.console.status(f"[bold green]{self.status_label(label)}"):
            yield
        self.completed_steps += 1
