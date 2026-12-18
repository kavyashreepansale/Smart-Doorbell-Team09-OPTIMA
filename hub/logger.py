"""Logging and JSON persistence helpers for the Smart Doorbell Hub."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from hub.config import RESULTS_DIR


def get_logger(name: str = "smart_doorbell") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json_result(data: Any, filename: str, results_dir: Path = RESULTS_DIR) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / filename
    payload = data.model_dump() if hasattr(data, "model_dump") else data
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path
