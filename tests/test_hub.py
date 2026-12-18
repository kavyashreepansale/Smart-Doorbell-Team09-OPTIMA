"""Automated test suite for the Multi-Modal Edge AI Smart Doorbell Hub."""
from pathlib import Path
import json
import numpy as np
import pytest

from Assignment2_Audio.audio_utils import features as extract_log_mel
from hub.audio_module import AudioModule
from hub.battery_module import BatteryModule
from hub.board_check import check_board
from hub.decision_engine import DecisionEngine
from hub.gesture_module import GestureModule
from hub.logger import save_json_result
from hub.main import DEFAULT_BATTERY_READING, SmartDoorbellHub
from hub.schemas import AudioResult, BatteryResult, GestureResult


def test_battery_model_loads_and_predicts():
    mod = BatteryModule()
    assert mod.loaded is True
    res = mod.predict(DEFAULT_BATTERY_READING)
    assert res.status == "success"
    assert res.prediction["days_left"] > 0
    assert res.prediction["health_status"] in ("GOOD", "LOW", "CRITICAL")


def test_battery_invalid_input_rejected():
    mod = BatteryModule()
    bad = dict(DEFAULT_BATTERY_READING)
    bad["battery_v"] = -2.0  # out of (0, 5.0]
    res = mod.predict(bad)
    assert res.status == "failure"
    assert "Invalid battery input" in (res.error or "")


def test_audio_preprocessing_and_inference():
    mod = AudioModule()
    assert mod.loaded is True
    # Dataset clip inference
    res = mod.predict_dataset_clip(16)
    assert res.status == "success"
    assert res.input_source == "dataset_sample"
    assert res.prediction["predicted_class"] in mod.classes

    # Raw waveform preprocessing + inference
    t = np.arange(16000, dtype=np.float32) / 16000.0
    sine = 0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    frames = extract_log_mel(sine, fs=16000, win=480, hop=320, nfft=512, mels=40)
    assert frames.shape == (49, 40)
    w_res = mod.predict_waveform(sine, fs=16000, source="generated_sample")
    assert w_res.status == "success"
    assert w_res.input_source == "generated_sample"


def test_gesture_model_loads_and_predicts():
    mod = GestureModule()
    assert mod.loaded is True
    assert mod.name == "ptq8"
    res = mod.predict_test_sample(0)
    assert res.status == "success"
    assert res.prediction["predicted_class"] in mod.classes
    assert res.prediction["weight_bits"] == 8


def test_gesture_invalid_shape_rejected():
    mod = GestureModule()
    bad_win = np.zeros((50, 6), dtype=np.int16)
    res = mod.predict_window(bad_win)
    assert res.status == "failure"
    assert "Expected window shape" in (res.error or "")


def test_missing_model_handling(tmp_path: Path):
    b_mod = BatteryModule(model_path=tmp_path / "missing.pt", config_path=tmp_path / "missing.json")
    assert b_mod.loaded is False
    assert b_mod.predict(DEFAULT_BATTERY_READING).status == "failure"

    a_mod = AudioModule(dataset_path=tmp_path / "missing.npz")
    assert a_mod.loaded is False
    assert a_mod.predict_dataset_clip(0).status == "failure"

    g_mod = GestureModule(model_path=tmp_path / "missing.npz")
    assert g_mod.loaded is False
    assert g_mod.predict_test_sample(0).status == "failure"


def test_decision_engine_rules():
    good_bat = BatteryResult(input={}, prediction={"days_left": 90.0}, status="success")
    crit_bat = BatteryResult(input={}, prediction={"days_left": 3.0}, status="success")

    def aud(cls):
        return AudioResult(input_source="dataset_sample", prediction={"predicted_class": cls}, status="success")

    def ges(cls):
        return GestureResult(input_source="dataset_sample", prediction={"predicted_class": cls}, status="success")

    assert DecisionEngine.decide(good_bat, aud("stop"), ges("wave")).action == "DO_NOT_DISTURB"
    assert DecisionEngine.decide(good_bat, aud("_silence"), ges("tilt")).action == "DO_NOT_DISTURB"
    assert DecisionEngine.decide(crit_bat, aud("_silence"), ges("wave")).action == "LOW_BATTERY_ALERT"
    assert DecisionEngine.decide(good_bat, aud("_silence"), ges("shake")).action == "URGENT_ALERT"
    assert DecisionEngine.decide(good_bat, aud("on"), ges("wave")).action == "RING_AND_WELCOME"
    assert DecisionEngine.decide(good_bat, aud("_silence"), ges("knock")).action == "RING_DOORBELL"
    assert DecisionEngine.decide(good_bat, aud("_silence"), ges("circle")).action == "RECORD_MESSAGE"
    assert DecisionEngine.decide(good_bat, aud("go"), ges("idle")).action == "ACTIVATE_GREETING"
    assert DecisionEngine.decide(good_bat, aud("_silence"), ges("idle")).action == "STANDBY"

    failed = BatteryResult(input={}, prediction={}, status="failure", error="missing")
    assert DecisionEngine.decide(failed, aud("on"), ges("wave")).action == "SYSTEM_DEGRADED"


def test_integrated_hub_and_json_output(tmp_path: Path):
    hub = SmartDoorbellHub()
    res = hub.run_complete(battery_reading=DEFAULT_BATTERY_READING, audio_clip_id=16, gesture_test_index=0)
    assert res.battery.status == "success"
    assert res.audio.status == "success"
    assert res.gesture.status == "success"
    assert res.decision is not None
    out = save_json_result(res, "test_run.json", results_dir=tmp_path)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["run_id"] == res.run_id
    assert loaded["execution_mode"] == "laptop_demo"


def test_esp32_hardware_handshake():
    bc = check_board()
    if not bc.board_connected:
        pytest.skip(f"Hardware-dependent test skipped: {bc.error}")
    assert bc.response_received is not None
