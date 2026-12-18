# Complete Presentation & Study Guide: Multi-Modal Edge AI Smart Doorbell

**Team 9 (OPTIMA):** Dhanush M, Keshamreddy Harshitha, Meghana, Kavyashree  
**Final Project Folder:** `C:\Users\Kavya Panasale\Desktop\Smart_Doorbell_Final\Complete_Smart_Doorbell`

---

## A. Project Overview

### What does the Smart Doorbell project do?
Our project turns a normal doorbell into an intelligent **Multi-Modal Edge AI Smart Doorbell**. Instead of just having one physical push-button, our system understands **three different kinds of information** at the same time:
1. **Battery Health (Assignment 1):** Predicts how many days of battery life are left before the doorbell needs recharging.
2. **Voice / Audio Commands (Assignment 2):** Recognizes spoken commands like `on`, `off`, `stop`, and `go` (as well as unknown speech and silence).
3. **Hand Gestures (Assignments 3 & 4):** Recognizes 6 hand motions near the door: `idle`, `wave` (ring), `circle` (leave a message), `shake` (urgent), `knock`, and `tilt` (do not disturb).

### Why is a normal doorbell limited?
A normal doorbell only knows one thing: *someone pressed the button*. It cannot tell if a delivery person is in a hurry (`shake`), if someone wants to leave a voice message (`circle`), if the homeowner wants quiet hours (`stop` / `tilt`), or if the battery is about to die in 2 days.

### Why is Edge AI useful here?
- **Low Latency:** Decisions happen locally in milliseconds without waiting for a cloud server.
- **Privacy:** Audio and motion data stay on the local device/hub instead of being uploaded to the internet.
- **Offline Reliability:** Even if Wi-Fi is slow or down, local models still work.
- **Low Power & Cost:** Small quantized models fit into a cheap \$5–\$10 microcontroller (ESP32-S3) instead of needing an expensive GPU server.

### What makes it Multi-Modal?
"Modality" means a type of sensor input. Using **one** modality (only audio, or only motion) can be noisy or ambiguous. Combining **three** modalities—battery telemetry + audio + gesture—lets the **Decision Engine** make smarter, safer decisions (for example, `on` + `wave` triggers `RING_AND_WELCOME`, while `stop` or `tilt` triggers `DO_NOT_DISTURB`).

---

## B. Complete Architecture

### System Architecture Diagram

```mermaid
flowchart TD
    IN[Inputs: Battery Readings, Audio Dataset/WAV, 6-Axis IMU Window] --> HUB[SmartDoorbellHub - hub/main.py]
    HUB --> BAT[BatteryModule: PyTorch 5->32->32->1]
    HUB --> AUD[AudioModule: 40-Mel + Nearest Centroid]
    HUB --> GES[GestureModule: PTQ8 Int8 MLP 600->64->32->6]
    BAT --> DEC[DecisionEngine: 8 Explainable Rules]
    AUD --> DEC
    GES --> DEC
    DEC --> ACT[Final Doorbell Action + Priority + Battery Advisory]
    DEC --> LOG[JSON Logger: results/run_*.json]
    HUB --> UI[Streamlit Dashboard: hub/dashboard.py]
    HUB -.->|USB/UART Serial when connected| ESP[ESP32-S3-N16R8]
```

### Software & Hardware Inference Split
- **On Laptop (Python `hub/`):** Battery PyTorch MLP, Audio 80-D Nearest-Centroid classifier, Gesture PTQ8 integer forward pass (exact match to `mlp.h`), Decision Engine, and Streamlit Dashboard.
- **On ESP32-S3-N16R8 (when connected via USB):**
  - `firmware/Smart_Doorbell_ESP32/Smart_Doorbell_ESP32.ino` runs the **PTQ8 Gesture MLP** directly on the microcontroller (749 µs with ESP-NN SIMD).
  - `firmware/audio_original/doorbell_board_starter.ino` runs **40-band log-mel FFT feature extraction** directly on the microcontroller (593 µs/frame avg).

---

## C. Explaining Each AI Module

### 1. Battery Intelligence (`hub/battery_module.py`)
- **Purpose:** Predict remaining battery life in days so the doorbell can warn the owner or enter eco-mode before dying.
- **Inputs (5 numbers):** `battery_v` (Volts), `temp_c` (°C), `rings_per_day`, `wifi_rssi_dbm` (signal strength), `age_months`.
- **Dataset:** `Assignment1_Battery/data/team_09_train.csv`.
- **Preprocessing:** Z-score normalization `(x - mu) / sd` using training mean/std saved in `models/battery_config.json`.
- **Model Architecture:** PyTorch `BatteryNet` (`5 -> 32 -> 32 -> 1` with ReLU activations, **1,281 parameters**).
- **Training & Format:** Trained in `train.py` with MSE loss; saved as `models/battery_model.pt`.
- **Output & Performance:** Continuous `days_left` (clamped ≥ 0), **Validation MAE = 3.46 days**. Health status: `GOOD` (≥ 21 days), `LOW` (7–21 days), `CRITICAL` (< 7 days).

### 2. Audio Command Recognition (`hub/audio_module.py`)
- **Purpose:** Recognize 1-second spoken commands at the door.
- **Classes (6):** `on`, `off`, `stop`, `go`, `_unknown`, `_silence`.
- **Dataset:** `Assignment2_Audio/team_09_dataset.npz` (144 clips × 49 frames × 40 mel bands = 7,056 frames; 96 train clips, 48 test clips).
- **Feature Extraction:** 16 kHz, 16-bit PCM, 30 ms window (`480` samples), 20 ms hop (`320` samples), 512-point FFT, 40 HTK mel bands → `10 * log10(mel_energy)`. Each clip's `(49, 40)` matrix is summarized into an **80-D vector** (40-D mean + 40-D std).
- **Model & Inference:** Nearest-Centroid Classifier (from `mission5_analysis.py`). Computes Z-scored Euclidean distance to each of the 6 class centroids and picks the closest class.
- **Performance:** **62.50% (30/48)** held-out test accuracy (matching laptop float32 and ESP32-S3 16 kHz int16 features with only `0.0050 dB` mean domain shift).

### 3. Gesture Recognition (`hub/gesture_module.py`)
- **Purpose:** Recognize hand gestures from a 6-axis IMU (accelerometer `ax, ay, az` + gyroscope `gx, gy, gz`) at 50 Hz over 2 seconds (`100 × 6 = 600` inputs).
- **Classes (6):** `idle`, `wave` (ring), `circle` (leave message), `shake` (urgent), `knock` (ring), `tilt` (do not disturb).
- **Model Variants Evaluated (Assignment 3 & 4):**
  - `model_float.npz` (32-bit float): **89.2%** accuracy, 165,446 bytes.
  - `model_ptq8.npz` (8-bit Post-Training Quantization): **89.2%** accuracy, 45,308 bytes (**Selected**).
  - `model_ptq2.npz` (2-bit PTQ): **51.7%** accuracy (too much quantization loss).
  - `model_qat2.npz` (2-bit Quantization-Aware Training): **88.3%** accuracy.
- **Why PTQ8?** It keeps the full 89.2% accuracy of the float model, shrinks weight size by ~4×, and runs in **749 µs** on the ESP32-S3 using ESP-NN SIMD instructions.

---

## D. Hardware Explanation (ESP32-S3-N16R8)

- **Microcontroller:** A tiny, low-power computer on a single chip designed to interact with sensors and run embedded code.
- **CPU:** Dual-core 240 MHz Xtensa LX7 with vector (SIMD) instructions for fast int8 math.
- **Flash (16 MB):** Non-volatile memory (keeps your firmware and stored files even when unplugged, like a USB drive).
- **Internal SRAM (~512 KB, ~300 KB free):** Ultra-fast working memory used while the program runs. Placing `PTQ8` weights in SRAM makes inference fastest.
- **PSRAM (8 MB OPI):** Extra external RAM chip on the module—slower than internal SRAM, but huge enough to buffer audio streams (4.6 MB).
- **Serial Communication (USB CDC / UART):** How Python on your laptop sends commands (`PING`, `INFO`, `STREAM`) and binary frames (`0xA5 0x5A`) over the USB cable to the ESP32-S3.
- **Arduino IDE & Firmware:** Arduino IDE compiles C/C++ sketches (`.ino` + `.h`) and flashes them onto the ESP32-S3.
- **Sensor Availability Note:** We have the **ESP32-S3-N16R8** board, but we do **not** have physical external microphone or IMU sensor modules wired to it. Therefore, all live demos use Team 9's real dataset samples (`dataset_sample`), and we never claim live microphone/IMU capture.

---

## E. Complete Presentation Script (6–7 Minutes)

- **[0:00–0:45] Introduction & Problem:** "Good morning everyone. I'm presenting our Team 9 OPTIMA project: the **Multi-Modal Edge AI Smart Doorbell**. A regular doorbell only has one button—it can't tell if someone is in an emergency, wants to leave a message, or if the doorbell's battery is about to die. Our goal was to build a smart doorbell system using Edge AI that combines battery health, voice commands, and hand gestures into one unified decision."
- **[0:45–1:45] Architecture:** "Our system has three AI modules connected to a central Python Integration Hub. First, Battery Intelligence predicts remaining battery days. Second, Audio Recognition classifies spoken commands. Third, Gesture Recognition classifies 6-axis hand motions. All three outputs go into an explainable Decision Engine that chooses the final doorbell action—like `RING_AND_WELCOME`, `URGENT_ALERT`, or `DO_NOT_DISTURB`."
- **[1:45–3:15] The Three AI Modules:**
  - "For **Battery**, we trained a small PyTorch neural network (`5→32→32→1`, 1,281 parameters) on voltage, temperature, rings per day, Wi-Fi signal, and age, achieving a validation MAE of 3.46 days."
  - "For **Audio**, we extract 40-band log-mel spectrograms (`win=480`, `hop=320`) and use an 80-D nearest-centroid classifier across 6 classes (`on`, `off`, `stop`, `go`, `_unknown`, `_silence`), achieving 62.5% accuracy on held-out clips."
  - "For **Gesture**, we trained a `600→64→32→6` MLP on 2-second IMU windows and compared float32, 8-bit PTQ, 2-bit PTQ, and 2-bit QAT. We selected **PTQ8** because it kept the full **89.2%** accuracy while shrinking the model 4× and running in **749 microseconds** on the ESP32-S3."
- **[3:15–4:15] Hardware & Firmware:** "Our target board is the **ESP32-S3-N16R8** with 16 MB Flash and 8 MB PSRAM. Because the audio feature-extraction sketch and the gesture MLP sketch use different serial protocols and flash partitions, we keep both original firmwares and provide a primary `Smart_Doorbell_ESP32` sketch for on-board gesture inference. Since we don't have physical external mic or IMU sensors attached, our live demo uses our real Team 9 dataset samples."
- **[4:15–5:45] Live Demo:** *(Run the Streamlit dashboard, show Battery, Audio, Gesture, and click `RUN COMPLETE SMART DOORBELL DEMO` to show `RING_AND_WELCOME` and the saved JSON file.)*
- **[5:45–6:30] Results, Limitations & Conclusion:** "All 8 software integration tests pass via `pytest`, and our JSON logs record every run honestly. In the future, adding an I2S microphone and MPU6050 IMU will enable full standalone sensing on the ESP32-S3. Thank you!"

---

## F. Exact Live Demonstration Procedure

1. **Open PowerShell:** Open Windows PowerShell and navigate to the project folder:
   - Command: `cd "C:\Users\Kavya Panasale\Desktop\Smart_Doorbell_Final\Complete_Smart_Doorbell"`
   - Say: *"I am opening our integrated Smart Doorbell project folder."*
2. **Run Automated Tests (Optional Proof):**
   - Command: `python -m pytest -v tests/test_hub.py`
   - Expected: `8 passed, 1 skipped` (hardware test skipped if board not plugged in).
3. **Launch the Dashboard:**
   - Command: `streamlit run hub/dashboard.py`
   - Expected: Browser opens `http://localhost:8501` showing **Multi-Modal Edge AI Smart Doorbell — Team 9 (OPTIMA)**.
4. **Demonstrate Complete Integrated Run:**
   - On the **Integrated Dashboard** tab, keep default battery values (`3.86 V`, `28 °C`, `5 rings/day`, `-66 dBm`, `22 months`), select Audio Clip `16 (on)` and Gesture `wave`.
   - Click **`RUN COMPLETE SMART DOORBELL DEMO`**.
   - Expected: Battery = `108.07 d (GOOD)`, Audio = `on`, Gesture = `wave`, Doorbell Action = **`RING_AND_WELCOME`**, saved to `results/run_complete_demo.json`.
   - Say: *"Here we see all three models running live and the Decision Engine combining 'on' + 'wave' into RING_AND_WELCOME."*
5. **Demonstrate Individual Tabs:**
   - Click **1. Battery Module** → lower Voltage to `3.2 V` → click `Run Battery Prediction` → show how `days_left` drops.
   - Click **2. Audio Module** → pick a `stop` clip → click `Run Audio Prediction`.
   - Click **3. Gesture Module** → pick a `shake` window → click `Run Gesture Prediction`.
6. **Stop Dashboard:** Press `Ctrl + C` in PowerShell.

---

## G. Exact Windows PowerShell Command Reference

Run all commands inside `C:\Users\Kavya Panasale\Desktop\Smart_Doorbell_Final\Complete_Smart_Doorbell`:

- **Open folder:** `cd "C:\Users\Kavya Panasale\Desktop\Smart_Doorbell_Final\Complete_Smart_Doorbell"`
- **Check Python & Git:** `python --version; git --version`
- **Create & activate virtual environment (if needed):**
  - `python -m venv .venv`
  - `.\.venv\Scripts\Activate.ps1`
- **Install dependencies:** `pip install -r requirements.txt`
- **Generate all demo JSONs & board check:** `python -m hub.main --demo all`
- **Check connected COM ports:** `[System.IO.Ports.SerialPort]::GetPortNames()` *(Do not assume COM6; check this output after plugging in the ESP32-S3.)*
- **Run board check only:** `python -m hub.board_check`
- **Run automated tests:** `python -m pytest -v tests/test_hub.py`
- **Launch Streamlit dashboard:** `streamlit run hub/dashboard.py`
- **Run integrated notebook:** `jupyter notebook notebooks/Smart_Doorbell_Integrated_Demo.ipynb`
- **Stop Streamlit/Jupyter:** `Ctrl + C`

---

## H. Hardware Demonstration Checklist

- [ ] **ESP32-S3-N16R8** board (Required for hardware demo)
- [ ] **USB-C data cable** (not charge-only!) (Required)
- [ ] **Windows Laptop** with Arduino IDE & Python 3.10+ (Required)
- [ ] **Arduino IDE Settings:** Board = `ESP32S3 Dev Module`, USB CDC On Boot = `Enabled`, PSRAM = `OPI PSRAM`, Flash Size = `16MB (128Mb)`
- [ ] **COM Port:** Verified via `[System.IO.Ports.SerialPort]::GetPortNames()` (not hardcoded to COM6)
- [ ] **Firmware:** `firmware/Smart_Doorbell_ESP32/Smart_Doorbell_ESP32.ino` uploaded
- [ ] **Serial Monitor / `board_check.py`:** Baud `115200` (or USB CDC), `PING` → `PONG`
- [ ] *(Optional Future Hardware)* INMP441 I2S Microphone & MPU6050 I2C IMU

---

## I. Likely Viva Questions & Answers (25 Questions)

1. **Why use Edge AI instead of sending everything to the cloud?**  
   Edge AI reduces latency, protects user privacy (audio/motion stay local), saves cloud bandwidth costs, and keeps working even if Wi-Fi drops.
2. **Why did you choose the ESP32-S3-N16R8?**  
   It has a 240 MHz dual-core CPU with AI SIMD vector instructions, 16 MB Flash, and 8 MB OPI PSRAM—plenty of memory for our quantized models and audio buffers.
3. **What is multi-modal AI?**  
   AI that combines multiple types of inputs (here: battery telemetry, audio commands, and 6-axis motion gestures) to make a more reliable decision than any single sensor alone.
4. **What is inference?**  
   Running a trained model on new input data to get a prediction (as opposed to training, which learns the weights).
5. **What is model quantization?**  
   Converting 32-bit floating-point weights into smaller 8-bit or 2-bit integers to shrink model size and speed up math on microcontrollers.
6. **Why did you choose PTQ8 over PTQ2 or QAT2 for Gesture?**  
   PTQ8 kept the full 89.2% float accuracy, shrank the model ~4× (from 165 KB to 45 KB), and runs in 749 µs with ESP-NN SIMD. PTQ2 dropped to 51.7%.
7. **What is the difference between PTQ and QAT?**  
   PTQ (Post-Training Quantization) quantizes a model *after* training. QAT (Quantization-Aware Training) simulates quantization *during* training so the network adapts and recovers accuracy (88.3% for QAT2 vs 51.7% for PTQ2).
8. **What is PSRAM vs Internal SRAM vs Flash?**  
   Flash (16 MB) is permanent storage for code/files. Internal SRAM (~300 KB free) is ultra-fast working memory. PSRAM (8 MB) is larger external RAM—slower than SRAM, faster than flash.
9. **What is serial communication?**  
   Sending data one bit/byte at a time over a USB/UART cable between the ESP32-S3 and Python on the laptop.
10. **Why use a central Integration Hub?**  
    It decouples the three AI models, validates inputs, handles errors gracefully, applies unified decision rules, and logs standardized JSON outputs.
11. **How do the three models interact?**  
    They run independently in `SmartDoorbellHub`, and their outputs (`days_left`, `predicted_class` for audio & gesture) are combined by `DecisionEngine`.
12. **What happens if one module fails or receives invalid input?**  
    Pydantic validation or model checks catch the error, mark `status="failure"`, and `DecisionEngine` returns `SYSTEM_DEGRADED` instead of crashing.
13. **Why use a separate Battery Intelligence model?**  
    A simple voltage threshold is inaccurate because temperature, Wi-Fi signal, ring frequency, and battery age all affect remaining days.
14. **What are the 5 inputs to the Battery model?**  
    `battery_v`, `temp_c`, `rings_per_day`, `wifi_rssi_dbm`, and `age_months`.
15. **What is the Battery model's architecture and accuracy?**  
    A `5→32→32→1` PyTorch MLP with ReLU (1,281 parameters) achieving a validation MAE of 3.46 days.
16. **How does the Audio module process sound?**  
    It computes 40-band HTK log-mel spectrograms (`win=480`, `hop=320`, `nfft=512` at 16 kHz) and summarizes each clip into an 80-D vector (40 mean + 40 std).
17. **What classifier does the Audio module use and what is its accuracy?**  
    A Nearest-Centroid Classifier across 6 classes (`on`, `off`, `stop`, `go`, `_unknown`, `_silence`), achieving 62.50% (30/48) on held-out test clips.
18. **Why is the Gesture input shape `(100, 6)`?**  
    It represents 2 seconds of 6-axis IMU data (`ax, ay, az, gx, gy, gz`) sampled at 50 Hz (`2 s × 50 Hz = 100` samples).
19. **How does Python's `GestureModule` match the ESP32-S3 C code?**  
    It implements the exact `floor(x + 0.5)` rounding, `[-127, 127]` clamping, and int32 accumulation from `doorbell_gesture/mlp.h`.
20. **Why can't the Audio and Gesture Arduino sketches run simultaneously?**  
    They use incompatible binary `STREAM` protocols (`'F'`/`'S'` vs `'P'`) and different flash partition layouts (LittleFS vs default).
21. **How do you verify if the ESP32-S3 is connected?**  
    Run `python -m hub.board_check`, which scans Windows COM ports, sends `PING`/`INFO`, and records the honest result in `results/board_check.json`.
22. **Are your audio and gesture inputs from live sensors?**  
    No—we do not have external mic or IMU hardware attached, so we use Team 9's real dataset samples (`team_09_dataset.npz` and `team_motion.py`) and label them `dataset_sample`.
23. **What is `RULE_01_DO_NOT_DISTURB` vs `RULE_02_CRITICAL_BATTERY`?**  
    If audio is `stop`/`off` or gesture is `tilt`, `RULE_01` triggers `DO_NOT_DISTURB`. Otherwise, if `days_left < 7.0`, `RULE_02` triggers `LOW_BATTERY_ALERT`.
24. **How do you test the software automatically?**  
    Using `pytest` (`tests/test_hub.py`), which runs 8 software tests (all passing) and skips the hardware test when no board is connected.
25. **What is needed to turn this into a standalone commercial product?**  
    Adding a physical I2S microphone (INMP441), a 6-axis IMU (MPU6050), a unified FreeRTOS firmware, and a real speaker/relay chime.

---

## J. Limitations & Future Work

- **Current Limitations:** No physical microphone or IMU sensors are attached; ESP32-S3 was not connected during automated testing (`board_connected: false` in `board_check.json`); audio and gesture firmwares must be flashed separately; `speech_pool.npz` was not included in the cloned Assignment 2 repo.
- **Future Enhancements:** Wire an INMP441 I2S mic and MPU6050 IMU to the ESP32-S3; unify audio + gesture into a dual-core FreeRTOS firmware; deploy BatteryNet directly in C on the ESP32-S3; add MQTT/Home Assistant notifications.
