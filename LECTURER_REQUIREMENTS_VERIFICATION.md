# Lecturer Requirements Verification — Team 9 (OPTIMA)

**Team Number:** `09` (`TEAMS.csv`: `9`)  
**Team Name:** `OPTIMA`  
**Final Local Repository:** `C:\Users\Kavya Panasale\Desktop\Smart_Doorbell_Final\Complete_Smart_Doorbell`

---

## Requirement-by-Requirement Verification Table

| Requirement | Exact Filename / Repository Location | Verification Performed | Verification Result | Remaining Manual Action |
|---|---|---|---|---|
| **1. Required Jupyter Notebook** | `notebooks/doorbell_gesture.ipynb` (original) & `notebooks/Smart_Doorbell_Integrated_Demo.ipynb` (integrated) | Opened both with `nbformat.read()` (38 cells & 10 cells); executed `Smart_Doorbell_Integrated_Demo.ipynb` top-to-bottom via `nbclient` | **PASSED** (both parse cleanly; integrated notebook executed with real outputs) | None |
| **2. Trained Battery Model** | `models/battery_model.pt` & `models/battery_config.json` (from `Assignment1_Battery/model/model.pt` & `config.json`) | Loaded in `BatteryModule`; verified 1,281 params and inference (`108.07` days) via `pytest` | **PASSED** | None |
| **3. Trained Gesture Models** | `models/gesture_ptq8.npz`, `models/gesture_qat2.npz`, `models/gesture_float.npz` (and `Assignment3_4_Gesture/model_ptq2.npz`) | Loaded all three in `GestureModule` and ran `predict_test_sample(0)` (`idle`) | **PASSED** | None |
| **4. Required Arduino `.ino` Sketch** | `firmware/Smart_Doorbell_ESP32/Smart_Doorbell_ESP32.ino` (plus `mlp.h`, `model.h`), `firmware/audio_original/doorbell_board_starter.ino`, `firmware/gesture_original/doorbell_gesture.ino` | Verified files exist; checked `arduino-cli` (`not on PATH`) and `Arduino IDE.exe` (`installed`) | **PRESENT (NOT COMPILED HERE)** | Open `.ino` in Arduino IDE, verify/compile for `ESP32S3 Dev Module`, and upload when board is connected |
| **5. Complete `hub/` Integration Code** | `hub/main.py`, `battery_module.py`, `audio_module.py`, `gesture_module.py`, `decision_engine.py`, `board_check.py`, `dashboard.py`, `schemas.py`, `logger.py`, `config.py` | Compiled all files (`py_compile`), ran `python -m hub.main --demo all`, ran `python -m pytest -v tests/test_hub.py` (`8 passed, 1 skipped`) | **PASSED** | None |
| **6. Required `run_*.json` Files** | `results/run_battery_demo.json`, `results/run_audio_demo.json`, `results/run_gesture_demo.json`, `results/run_complete_demo.json` | Parsed all 4 JSON files and verified real inference outputs (`108.07` days, `on`, `wave`, `RING_AND_WELCOME`) | **PASSED** | None |
| **7. Genuine `board_check.json`** | `results/board_check.json` | Executed `python -m hub.board_check`; verified COM4/COM5 Bluetooth ports detected, `board_connected: false` | **PASSED (HONEST HARDWARE ABSENCE)** | Plug in ESP32-S3 via USB-C data cable and re-run `python -m hub.board_check` if live board check is required |
| **8. Supporting Source Files** | `Assignment1_Battery/`, `Assignment2_Audio/`, `Assignment3_4_Gesture/`, `requirements.txt`, `.gitignore` | Verified 0 nested `.git` folders; all imports resolve cleanly | **PASSED** | None |
| **9. Final PDF Report (Exact Name)** | `reports/Team09_OPTIMA_Project_Report.pdf` | Verified file exists (`8,380` bytes) and was generated from actual project results | **PASSED** | None |
| **10. Public GitHub Repository** | Local git repo initialized at `Complete_Smart_Doorbell/.git` (156 files staged) | Verified `git init` and `git add .` locally; **not pushed to GitHub** (no remote URL / auth configured here) | **LOCAL GIT READY — NOT PUBLISHED** | Create public GitHub repo, run `git commit` + `git push`, and verify in an Incognito browser window |
