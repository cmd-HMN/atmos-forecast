import logging
import sys
import traceback
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

from common.config import LOG_DIR

console = Console()


def _build_file_handler(log_file: Path, level: int) -> logging.FileHandler:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setLevel(level)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handler.setFormatter(logging.Formatter(fmt))
    return handler


def setup_logging(
    log_name: str = "atmos", level: int = logging.INFO, use_rich: bool = True
) -> logging.Logger:
    log_file = LOG_DIR / f"{log_name}.log"
    file_handler = _build_file_handler(log_file, level)
    if use_rich:
        stream_handler: logging.Handler = RichHandler(
            console=console, show_time=False, show_path=False, rich_tracebacks=True
        )
        fmt = "%(message)s"
    else:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        fmt = "[%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt="[%X]",
        handlers=[stream_handler, file_handler],
        force=True,
    )
    return logging.getLogger(log_name)


def log_exception(logger: logging.Logger, exc: BaseException, context: str = "") -> str:
    tb = traceback.format_exc()
    prefix = f"{context}: " if context else ""
    logger.error(f"{prefix}{type(exc).__name__}: {exc}\n{tb}")
    return tb
