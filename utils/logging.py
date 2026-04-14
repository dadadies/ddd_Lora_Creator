import logging
import os
import sys
from datetime import datetime
from collections import deque


LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

log_file = os.path.join(LOG_DIR, f"lora_trainer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

# In-memory ring buffer for the UI log viewer
_session_log = deque(maxlen=500)


class SessionLogHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            _session_log.append(msg)
        except Exception:
            self.handleError(record)


def setup_logging():
    logger = logging.getLogger("lora_trainer")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # File handler — everything (debug level)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler — info and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    # Session handler — captures logs for the UI
    sh = SessionLogHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.addHandler(sh)

    return logger


def get_logger(name="lora_trainer"):
    return logging.getLogger(name)


def get_session_log():
    return "\n".join(_session_log)


def get_log_file_path():
    return log_file


log = setup_logging()
