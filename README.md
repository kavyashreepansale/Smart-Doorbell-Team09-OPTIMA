# Multi-Modal Edge AI Smart Doorbell (Team 9 — OPTIMA)

An integrated, demonstrable **Multi-Modal Edge AI Smart Doorbell** prototype combining three Edge AI subsystems into one unified hub, interactive Streamlit dashboard, and ESP32-S3 firmware suite.

## Original Assignment Repositories & Attribution

This project integrates the three AI255TBD Edge AI assignments created by **Team 9 (OPTIMA)** — **Dhanush M**, **Keshamreddy Harshitha**, **Meghana**, and **Kavyashree**:

1. **Assignment 1 — Battery Intelligence:** https://github.com/harshithareddy18-ai/edge-ai-team-9.git
2. **Assignment 2 — Audio Intelligence:** https://github.com/dhanushh1706/edge-ai-module2-team9.git
3. **Assignments 3 & 4 — Gesture Intelligence:** https://github.com/biradarmeghana6-star/Team9-EdgeAI-Doorbell.git

---

## Main Features

- **Battery Intelligence (`hub/battery_module.py`):** PyTorch MLP (`5 -> 32 -> 32 -> 1`, 1,281 params, `val_mae = 3.46` days) predicting remaining battery days from voltage, temperature, rings/day, Wi-Fi RSSI, and battery age.
- **Audio Command Recognition (`hub/audio_module.py`):** 40-band HTK log-mel feature extraction (`win=480`, `hop=320`, `nfft=512`) and 80-D nearest-centroid classifier (`on`, `off`, `stop`, `go`, `_unknown`, `_silence`, 62.50% test accuracy).
- **Gesture Recognition (`hub/gesture_module.py`):** 8-bit Post-Training Quantized (`PTQ8`) MLP (`600 -> 64 -> 32 -> 6`, 89.2% test accuracy) classifying 6-axis IMU motion windows (`idle`, `wave`, `circle`, `shake`, `knock`, `tilt`).
- **Explainable Decision Engine (`hub/decision_engine.py`):** Combines all three modalities into clear doorbell actions (`RING_AND_WELCOME`, `RING_DOORBELL`, `URGENT_ALERT`, `RECORD_MESSAGE`, `DO_NOT_DISTURB`, `LOW_BATTERY_ALERT`, `ACTIVATE_GREETING`, `STANDBY`).
- **Interactive Dashboard (`hub/dashboard.py`):** Streamlit web interface for individual module testing, integrated multi-modal runs, and live ESP32-S3 board checks.
- **Reproducible JSON Outputs (`results/`):** Saves `run_battery_demo.json`, `run_audio_demo.json`, `run_gesture_demo.json`, `run_complete_demo.json`, and `board_check.json`.

---

## Repository Structure

```text
Complete_Smart_Doorbell/
├── README.md
├── PROJECT_AUDIT.md
├── FINAL_COMPLETION_CHECKLIST.md
├── requirements.txt
├── .gitignore
├── Assignment1_Battery/          # Original Assignment 1 files (preserved)
├── Assignment2_Audio/            # Original Assignment 2 files (preserved)
├── Assignment3_4_Gesture/        # Original Assignment 3/4 files (preserved)
├── hub/                          # Central Python integration hub & Streamlit UI
├── firmware/
│   ├── Smart_Doorbell_ESP32/     # Primary on-board PTQ8 gesture inference sketch
│   ├── audio_original/           # Original Assignment 2 audio feature sketch
│   └── gesture_original/         # Original Assignment 3/4 gesture sketch
├── models/                       # Required trained model weights & configs
├── notebooks/
│   ├── doorbell_gesture.ipynb
│   └── Smart_Doorbell_Integrated_Demo.ipynb
├── results/                      # Generated run_*.json and board_check.json
├── tests/                        # Automated pytest suite
├── docs/                         # Presentation guide (MD + PDF) & technical docs
└── reports/
    └── Final_Project_Report.pdf
```

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Open the final project folder
cd "C:\Users\Kavya Panasale\Desktop\Smart_Doorbell_Final\Complete_Smart_Doorbell"

# 2. (Optional) Create and activate virtual environment, or use installed Python 3.14
pip install -r requirements.txt

# 3. Generate all demonstration JSON outputs and run hardware check
python -m hub.main --demo all

# 4. Run automated tests
python -m pytest -v tests/test_hub.py

# 5. Launch the interactive Streamlit dashboard
streamlit run hub/dashboard.py
```

---

## Hardware & Sensor Limitations

- **ESP32-S3-N16R8** (16 MB Flash, 8 MB OPI PSRAM, 240 MHz) is supported for USB/UART serial inference (`board_check.json` records the live COM port status).
- **No physical I2S microphone or MPU6050 IMU** is attached in the current prototype; audio and gesture demonstrations use Team 9's real dataset samples (`team_09_dataset.npz`, `team_motion.py`) and are explicitly labeled `dataset_sample`.
- Audio feature extraction firmware (`audio_original/`) and Gesture MLP firmware (`Smart_Doorbell_ESP32/`) are flashed separately due to incompatible binary `STREAM` protocols and flash partition layouts.

See [docs/PRESENTATION_GUIDE.md](docs/PRESENTATION_GUIDE.md) and [reports/Final_Project_Report.pdf](reports/Final_Project_Report.pdf) for full details.
