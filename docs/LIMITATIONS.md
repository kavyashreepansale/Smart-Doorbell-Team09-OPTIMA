# Project Limitations & Honest Boundaries

1. **No Live Microphone or IMU Hardware:** External I2S microphone and MPU6050 IMU modules are not available. All audio and gesture demonstrations use Team 9's real datasets (`team_09_dataset.npz` and `team_motion.py`) and are labeled `dataset_sample`.
2. **ESP32-S3 Not Currently Connected:** During testing, only Bluetooth serial ports (`COM4`, `COM5`) were present; `results/board_check.json` honestly records `board_connected: false`.
3. **Separate Audio & Gesture Firmware:** The two Arduino sketches cannot run simultaneously on one ESP32-S3 without rewriting their binary serial protocols and partition schemes.
4. **Missing `speech_pool.npz`:** The raw speech synthesizer pool from Assignment 2 is not included in the cloned repo, so audio dataset demonstrations use the pre-extracted 7,056 log-mel frames in `team_09_dataset.npz` (while `audio_utils.features()` remains available for `.wav` or generated waveforms).
5. **Laptop-Hosted Hub:** The Battery PyTorch model, Audio nearest-centroid classifier, and Decision Engine run on the laptop in Python, while the ESP32-S3 runs on-board Gesture PTQ8 inference or Audio log-mel extraction when connected.
