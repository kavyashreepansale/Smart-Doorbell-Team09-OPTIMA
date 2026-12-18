# Automated Test Results Summary

**Test Runner:** `pytest 9.2.0` on Python 3.14.5 (Windows)  
**Test File:** `tests/test_hub.py`  
**Execution Command:** `python -m pytest -v tests/test_hub.py`

## Summary
- **Total Collected:** 9
- **Passed:** 8
- **Failed:** 0
- **Skipped:** 1 (hardware-dependent)

| Test Case | Outcome | Notes |
|---|---|---|
| `test_battery_model_loads_and_predicts` | PASSED | Loads `battery_model.pt` and predicts `108.07` days |
| `test_battery_invalid_input_rejected` | PASSED | Rejects `battery_v = -2.0` gracefully |
| `test_audio_preprocessing_and_inference` | PASSED | Verifies `(49, 40)` log-mel extraction and centroid inference |
| `test_gesture_model_loads_and_predicts` | PASSED | Loads `gesture_ptq8.npz` (8-bit) and runs exact int8 forward pass |
| `test_gesture_invalid_shape_rejected` | PASSED | Rejects `(50, 6)` window shape gracefully |
| `test_missing_model_handling` | PASSED | Returns `status="failure"` without crashing |
| `test_decision_engine_rules` | PASSED | Verifies all 8 decision rules + module failure fallback |
| `test_integrated_hub_and_json_output` | PASSED | Verifies end-to-end run and JSON serialization |
| `test_esp32_hardware_handshake` | SKIPPED | No ESP32-S3 USB/UART COM port connected (only Bluetooth COM4/COM5) |
