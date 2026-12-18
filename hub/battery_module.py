"""Battery Intelligence inference module (reuses Assignment 1 BatteryNet)."""
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from pydantic import ValidationError

from Assignment1_Battery.app.model import FEATURES, BatteryNet
from hub.config import (
    BATTERY_CONFIG_PATH,
    BATTERY_CRITICAL_DAYS,
    BATTERY_LOW_DAYS,
    BATTERY_MODEL_PATH,
)
from hub.schemas import BatteryInput, BatteryResult


class BatteryModule:
    """Loads Team 9's trained BatteryNet (5 -> 32 -> 32 -> 1) and runs inference."""

    def __init__(
        self,
        model_path: Path = BATTERY_MODEL_PATH,
        config_path: Path = BATTERY_CONFIG_PATH,
    ):
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self.net = None
        self.mu = None
        self.sd = None
        self.cfg: Dict[str, Any] = {}
        self.loaded = False
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.config_path.exists():
            self.load_error = f"Missing battery config: {self.config_path}"
            return
        if not self.model_path.exists():
            self.load_error = f"Missing battery model weights: {self.model_path}"
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.cfg = json.load(f)
            hidden = tuple(self.cfg["hidden"])
            net = BatteryNet(hidden)
            net.load_state_dict(torch.load(self.model_path, map_location="cpu", weights_only=True))
            net.eval()
            self.net = net
            self.mu = np.array(self.cfg["mu"], dtype=np.float32)
            self.sd = np.array(self.cfg["sd"], dtype=np.float32)
            self.loaded = True
        except Exception as exc:
            self.load_error = f"Failed to load battery model: {exc}"
            self.loaded = False

    def predict(self, reading: Dict[str, Any] | BatteryInput) -> BatteryResult:
        raw_dict = reading.model_dump() if isinstance(reading, BatteryInput) else dict(reading)
        if not self.loaded:
            return BatteryResult(
                input=raw_dict,
                prediction={},
                status="failure",
                error=self.load_error or "Battery model not loaded",
            )
        try:
            validated = reading if isinstance(reading, BatteryInput) else BatteryInput(**reading)
        except ValidationError as exc:
            return BatteryResult(
                input=raw_dict,
                prediction={},
                status="failure",
                error=f"Invalid battery input: {exc.errors()[0]['msg']} ({exc.errors()[0]['loc']})",
            )

        x = np.array([[getattr(validated, f) for f in FEATURES]], dtype=np.float32)
        x_norm = (x - self.mu) / self.sd
        with torch.no_grad():
            y = float(self.net(torch.from_numpy(x_norm)).item())
        days_left = round(max(y, 0.0), 2)

        if days_left < BATTERY_CRITICAL_DAYS:
            health_status = "CRITICAL"
        elif days_left < BATTERY_LOW_DAYS:
            health_status = "LOW"
        else:
            health_status = "GOOD"

        return BatteryResult(
            input=validated.model_dump(),
            prediction={
                "days_left": days_left,
                "health_status": health_status,
                "model_val_mae_days": self.cfg.get("val_mae"),
                "team": self.cfg.get("team", 9),
            },
            status="success",
        )
