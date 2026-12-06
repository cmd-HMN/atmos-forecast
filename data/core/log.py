import logging

from common.config import LOG_DIR
from common.logging import console, log_exception
from common.logging import setup_logging as _setup_common_logging

__all__ = ["LOG_DIR", "console", "log_exception", "setup_logging"]


def setup_logging(level: int = logging.INFO, use_rich: bool = True) -> logging.Logger:
    return _setup_common_logging("data", level=level, use_rich=use_rich)
