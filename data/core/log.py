import logging
from pathlib import Path
from rich.console import Console
from rich.logging import RichHandler

console = Console()
LOG_DIR = Path(__file__).resolve().parent.parent.parent / "log"

def _get_file_handler(level: int) -> logging.FileHandler:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_DIR / "data.log", encoding="utf-8")
    fh.setLevel(level)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    fh.setFormatter(logging.Formatter(fmt))
    return fh

def setup_logging(level: int = logging.INFO) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_handler = _get_file_handler(level)
    rich_handler = RichHandler(
        console=console, show_time=False, show_path=False
    )
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[rich_handler, file_handler],
        force=True,
    )

setup_logging()
