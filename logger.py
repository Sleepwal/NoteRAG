import logging
import logging.handlers
import os
import re
import sys
from pathlib import Path


LOG_DIR = Path(__file__).parent / "logs"
LOG_FILE = LOG_DIR / "note_rag.log"

_SENSITIVE_PATTERNS = [
    (re.compile(r"(api[_-]?key|token|secret|password|passwd|auth[_-]?key|bearer)\s*[=:]\s*['\"]?([^\s'\"]{8,})", re.IGNORECASE), r"\1=***REDACTED***"),
    (re.compile(r"(cloudflare\.com/client/v4/accounts/)[a-f0-9]{32,}", re.IGNORECASE), r"\1***REDACTED***"),
    (re.compile(r"\b[a-f0-9]{40,}\b"), "***REDACTED***"),
]


class SensitiveDataFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str) and record.args:
            try:
                formatted = record.msg % record.args
                record.msg = self._redact(formatted)
                record.args = None
            except (TypeError, ValueError):
                record.msg = self._redact(record.msg)
                if isinstance(record.args, tuple):
                    record.args = tuple(self._redact(str(a)) if not isinstance(a, (int, float)) else a for a in record.args)
        elif isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        return True

    @staticmethod
    def _redact(text: str) -> str:
        for pattern, replacement in _SENSITIVE_PATTERNS:
            text = pattern.sub(replacement, text)
        return text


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
    _logger.addFilter(SensitiveDataFilter())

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

    file_handler = logging.handlers.RotatingFileHandler(
        LOG_FILE, encoding="utf-8", maxBytes=5 * 1024 * 1024, backupCount=3,
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    _logger.addHandler(file_handler)

    return _logger
