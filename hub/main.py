"""Central Smart Doorbell Integration Hub & CLI demo runner."""
import argparse
import uuid
from typing import Any, Dict, Optional

from hub.audio_module import AudioModule
from hub.battery_module import BatteryModule
from hub.board_check import check_board
from hub.decision_engine import DecisionEngine
from hub.gesture_module import GestureModule
from hub.logger import get_logger, save_json_result, utc_timestamp
from hub.schemas import AudioResult, BatteryResult, GestureResult, IntegratedRunResult


DEFAULT_BATTERY_READING: Dict[str, float] = {
    "battery_v": 3.86,
    "temp_c": 28.0,
    "rings_per_day": 5.0,
    "wifi_rssi_dbm": -66.0,
    "age_months": 22.0,
}


class SmartDoorbellHub:
    """Coordinates Battery, Audio, Gesture modules and DecisionEngine."""

    def __init__(self) -> None:
        self.log = get_logger("SmartDoorbellHub")
        self.battery = BatteryModule()
        self.audio = AudioModule()
        self.gesture = GestureModule()
        self.engine = DecisionEngine()

    def status(self) -> Dict[str, Any]:
        return {
            "battery_loaded": self.battery.loaded,
            "battery_error": self.battery.load_error,
            "audio_loaded": self.audio.loaded,
            "audio_error": self.audio.load_error,
            "gesture_loaded": self.gesture.loaded,
            "gesture_error": self.gesture.load_error,
        }

    def run_battery(self, reading: Dict[str, Any]) -> BatteryResult:
        return self.battery.predict(reading)

    def run_audio_clip(self, clip_id: int) -> AudioResult:
        return self.audio.predict_dataset_clip(clip_id)

    def run_gesture_sample(self, test_index: int) -> GestureResult:
        return self.gesture.predict_test_sample(test_index)

    def run_complete(
        self,
        battery_reading: Optional[Dict[str, Any]] = None,
        audio_clip_id: int = 16,  # first test clip of 'on'
        gesture_test_index: int = 1,
        execution_mode: str = "laptop_demo",
    ) -> IntegratedRunResult:
        reading = battery_reading or dict(DEFAULT_BATTERY_READING)
        bat_res = self.run_battery(reading)
        aud_res = self.run_audio_clip(audio_clip_id)
        ges_res = self.run_gesture_sample(gesture_test_index)
        decision = self.engine.decide(bat_res, aud_res, ges_res)

        run_id = f"run_{uuid.uuid4().hex[:10]}"
        self.log.info(
            "Run %s | battery=%s | audio=%s | gesture=%s -> action=%s",
            run_id,
            bat_res.prediction.get("days_left", "ERR"),
            aud_res.prediction.get("predicted_class", "ERR"),
            ges_res.prediction.get("predicted_class", "ERR"),
            decision.action,
        )
        return IntegratedRunResult(
            run_id=run_id,
            timestamp=utc_timestamp(),
            execution_mode=execution_mode,
            battery=bat_res,
            audio=aud_res,
            gesture=ges_res,
            decision=decision,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Doorbell Hub CLI")
    parser.add_argument(
        "--demo",
        choices=["battery", "audio", "gesture", "complete", "board", "all"],
        default="all",
        help="Which demo/check JSON outputs to generate in results/",
    )
    args = parser.parse_args()
    hub = SmartDoorbellHub()

    if args.demo in ("battery", "all"):
        bat = hub.run_battery(DEFAULT_BATTERY_READING)
        res = IntegratedRunResult(
            run_id=f"bat_{uuid.uuid4().hex[:8]}",
            timestamp=utc_timestamp(),
            execution_mode="laptop_demo",
            battery=bat,
        )
        save_json_result(res, "run_battery_demo.json")

    if args.demo in ("audio", "all"):
        # Clip 16 is the first held-out test clip of 'on'
        aud = hub.run_audio_clip(16)
        res = IntegratedRunResult(
            run_id=f"aud_{uuid.uuid4().hex[:8]}",
            timestamp=utc_timestamp(),
            execution_mode="laptop_demo",
            audio=aud,
        )
        save_json_result(res, "run_audio_demo.json")

    if args.demo in ("gesture", "all"):
        ges = hub.run_gesture_sample(0)
        res = IntegratedRunResult(
            run_id=f"ges_{uuid.uuid4().hex[:8]}",
            timestamp=utc_timestamp(),
            execution_mode="laptop_demo",
            gesture=ges,
        )
        save_json_result(res, "run_gesture_demo.json")

    if args.demo in ("complete", "all"):
        # Pick a 'wave' gesture test index dynamically
        wave_idx = next(
            (s["test_index"] for s in hub.gesture.list_test_samples() if s["label"] == "wave"),
            0,
        )
        comp = hub.run_complete(
            battery_reading=DEFAULT_BATTERY_READING,
            audio_clip_id=16,  # 'on' test clip
            gesture_test_index=wave_idx,
        )
        save_json_result(comp, "run_complete_demo.json")

    if args.demo in ("board", "all"):
        bc = check_board()
        save_json_result(bc, "board_check.json")


if __name__ == "__main__":
    main()
