import logging
import os
import sys
from pathlib import Path


LOG_DIR = Path(__file__).parent / "logs"
LOG_FILE = LOG_DIR / "note_rag.log"

_logger: logging.Logger | None = None


def get_logger(name: str = "note_rag") -> logging.Logger:
    """获取配置好的 logger 实例。

    Args:
        name: logger 名称

    Returns:
        配置好的 Logger 实例
    """
    global _logger
    if _logger is not None:
        return _logger.getChild(name) if name != "note_rag" else _logger

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    _logger = logging.getLogger("note_rag")

    level_str = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_str, logging.INFO)
    _logger.setLevel(level)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(level)
    console_handler.setFormatter(fmt)
    _logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    _logger.addHandler(file_handler)

    return _logger
