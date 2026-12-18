# Project Audit: Multi-Modal Edge AI Smart Doorbell (Team 9 — OPTIMA)

**Audit Date:** 2026-12-19  
**Workspace:** `C:\Users\Kavya Panasale\Desktop\Smart_Doorbell_Final\Complete_Smart_Doorbell`  
**Hardware Target:** ESP32-S3-DevKitC-1 N16R8 (16 MB Flash, 8 MB OPI PSRAM, 240 MHz dual-core)

---

## 1. Existing Assignments & File Inventory

### Assignment 1 — Battery Intelligence (`Assignment1_Battery/`)
- **Original Repo:** `https://github.com/harshithareddy18-ai/edge-ai-team-9.git`
- **Key Files:**
  - `app/model.py`: `BatteryNet` PyTorch `nn.Module` (`5 -> 32 -> 32 -> 1`, ReLU activations, 1,281 parameters).
  - `app/main.py`: FastAPI service (`GET /`, `GET /health`, `GET /model_info`, `POST /predict`, `POST /predict_batch`) with Pydantic range validation and per-stage latency timing.
  - `model/model.pt`, `model/config.json`: Trained Team 9 weights (`val_mae: 3.46` days) and normalization stats (`mu`, `sd`, `hidden: [32, 32]`).
  - `train.py`: Training script with glitch filtering, linear baseline, and z-score normalization.
  - `data/team_09_train.csv`: Team 9 battery log dataset.
  - `client/bench.py`, `plot_mission1.py`, `plot_mission2.py`, `bench_*.csv`: Benchmarking and plotting scripts.

### Assignment 2 — Audio Intelligence (`Assignment2_Audio/`)
- **Original Repo:** `https://github.com/dhanushh1706/edge-ai-module2-team9.git`
- **Key Files:**
  - `doorbell_board_starter/doorbell_board_starter.ino`, `features.h`, `partitions.csv`: ESP32-S3 firmware performing real-time audio framing (`win=480`, `hop=320`, `nfft=512`, `mels=40`), radix-2 FFT + sparse HTK mel filterbank (`593 µs/frame` avg), PSRAM ring-buffer, and LittleFS `/rec.bin` persistence.
  - `audio_utils.py`: Exact NumPy equivalent of `features.h` (`quantise`, `pack`, `unpack`, `sqnr_db`, `mel_filterbank`, `dct_matrix`, `features`).
  - `board_link.py`: Serial binary protocol (`0xA5 0x5A` up, `0xB5 0x5B` down) with CRC-32 and text commands (`PING`, `INFO`, `BAUD`, `STREAM`, `SAVE`, `DUMP`, `CRC`, `FREE`).
  - `team_audio.py`: Deterministic clip generator (requires `speech_pool.npz`, which is **not** included in the cloned repo).
  - `team_09_dataset.npz`, `team_09_dataset.csv`: 7,056 pre-extracted log-mel frames (144 clips × 49 frames × 40 bands across 6 classes: `on`, `off`, `stop`, `go`, `_unknown`, `_silence`).
  - `mission5_analysis.py`: Evaluates domain shift and trains a **nearest-centroid classifier** on 80-D clip vectors (40-D mean + 40-D std across 49 frames), achieving **62.50% (30/48)** test accuracy on both laptop float32 and ESP32-S3 16 kHz int16 features.
  - `mission1_results.json` – `mission5_results.json`, `data_card.md`, `Team_09_OPTIMA_Module2_Report.pdf`.

### Assignment 3 & 4 — Gesture Intelligence (`Assignment3_4_Gesture/`)
- **Original Repo:** `https://github.com/biradarmeghana6-star/Team9-EdgeAI-Doorbell.git`
- **Key Files:**
  - `doorbell_gesture.ipynb`: 38-cell notebook covering dataset generation, float32 MLP training (`600 -> 64 -> 32 -> 6`), PTQ8, PTQ2, QAT2, C export, and ESP32-S3 benchmarking.
  - `team_motion.py`: Synthetic 6-axis IMU generator (`ax, ay, az, gx, gy, gz` at 50 Hz, 100 samples = 2 s window, int16 counts) for 6 classes (`idle`, `wave`, `circle`, `shake`, `knock`, `tilt`), 600 train / 120 test windows for Team 9.
  - `model_float.npz` (89.2%), `model_ptq8.npz` (89.2%), `model_ptq2.npz` (51.7%), `model_qat2.npz` (88.3%).
  - `export_model.py`: Exports `.npz` to `doorbell_gesture/model.h`.
  - `doorbell_gesture/doorbell_gesture.ino`, `mlp.h`, `model.h`: ESP32-S3 firmware running `600 -> 64 -> 32 -> 6` MLP with `c`, `ansi`, and `simd` kernels (ESP-NN), `PLACE` (`flash`, `sram`, `psram`), and `BENCH`.
  - `board_link.py`, `run_on_board.py`, `results_*.json`.

---

## 2. Subsystem Data Flow & Inference Architecture

| Module | Input | Preprocessing | Model | Output |
|---|---|---|---|---|
| **Battery** | 5 scalars: `battery_v`, `temp_c`, `rings_per_day`, `wifi_rssi_dbm`, `age_months` | Z-score `(x - mu) / sd` | PyTorch `BatteryNet` (`5->32->32->1`, ReLU) | `days_left` (float ≥ 0) |
| **Audio** | `(49, 40)` log-mel frames (from `team_09_dataset.npz` or 16 kHz `.wav` via `audio_utils.features`) | Per-clip mean+std (`80-D`), Z-score `(v - mu) / sd` | Nearest-Centroid Classifier (6 centroids) | Class (`on`, `off`, `stop`, `go`, `_unknown`, `_silence`) + distance-based confidence |
| **Gesture** | `(100, 6)` int16 IMU window (from `team_motion.py`) | Channel-wise `(x - mu) / sd`, int8 quantize (`round(x / in_scale0)`, clip `[-127, 127]`) | `model_ptq8.npz` (`600->64->32->6` int8 MLP, matching `mlp.h`) | Class (`idle`, `wave`, `circle`, `shake`, `knock`, `tilt`) + logits/softmax confidence |

**Chosen Gesture Model:** `model_ptq8.npz` (8-bit Post-Training Quantization) — matches the float baseline's **89.2% (107/120)** test accuracy, reduces weight storage from 165,446 bytes to 45,308 bytes (`model_bytes = 41,048` in `model.h`), and achieved `749 µs` warm inference with ESP-NN SIMD on ESP32-S3.

---

## 3. Firmware & Hardware Compatibility Analysis

- **Audio Firmware (`doorbell_board_starter.ino`)** vs **Gesture Firmware (`doorbell_gesture.ino`)**:
  - Both use `0xA5 0x5A` / `0xB5 0x5B` binary serial framing and text commands (`PING`, `INFO`, `STREAM`).
  - **Conflict 1 (Protocol Collision):** Both define `STREAM` with incompatible payload formats (16-bit/8-bit audio samples vs `100x6` int16 IMU windows) and incompatible binary response frame types (`'F'`/`'S'` vs `'P'`).
  - **Conflict 2 (Partition & Storage):** Audio firmware requires LittleFS (`partitions.csv`: 3 MB app + ~12.9 MB LittleFS) and PSRAM ring buffering; Gesture firmware uses `esp_nn.h` and internal SRAM/PSRAM placement.
  - **Conflict 3 (No External Sensors):** Neither sketch reads physical GPIO/I2S/I2C sensors; both expect streamed sample data over USB/UART from the host PC.
  - **Resolution:** Retain both original sketches in `firmware/audio_original/` and `firmware/gesture_original/`, and provide a clean integrated `firmware/Smart_Doorbell_ESP32/Smart_Doorbell_ESP32.ino` that runs `PING`, `INFO`, and on-board Gesture PTQ8 inference (or a clear firmware-selection guide for Audio feature streaming vs Gesture inference). Do **not** claim simultaneous on-board audio+gesture streaming without switching firmware.

---

## 4. What Works, What Is Missing, and Hardware Boundaries

- **Already Working (Offline / Laptop):**
  - Battery PyTorch model (`model.pt`, `config.json`) loads and predicts `days_left`.
  - Audio dataset (`team_09_dataset.npz`) and `audio_utils.py` + `mission5_analysis.py` nearest-centroid classifier work offline.
  - Gesture `model_ptq8.npz` + `team_motion.py` + integer forward pass (`mlp.h` equivalent in NumPy) work offline.
- **Missing Integration Components (to be built in `hub/`):**
  - Unified Python integration hub (`hub/`) loading all three models, validating inputs, running inference, and combining predictions via an explainable `DecisionEngine`.
  - Streamlit interactive demonstration dashboard (`hub/dashboard.py`).
  - Standardized JSON output generation (`results/run_*.json`, `results/board_check.json`).
  - Integrated Jupyter notebook (`notebooks/Smart_Doorbell_Integrated_Demo.ipynb`).
  - Automated `pytest` suite (`tests/`).
- **Hardware Status:**
  - Currently connected serial ports on this Windows machine: `COM4`, `COM5` (Bluetooth serial links only; **no ESP32-S3 USB/UART port detected**).
  - External I2S microphone and MPU6050 IMU are **not** available. All audio and gesture inputs in laptop demos use the real Team 9 datasets (`team_09_dataset.npz` and `team_motion.py`) and are explicitly labeled as `dataset_sample` or `generated_sample`.
