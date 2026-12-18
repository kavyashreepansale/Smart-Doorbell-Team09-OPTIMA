"""Central configuration and file paths for the Smart Doorbell Hub."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
ASSIGNMENT1_DIR = PROJECT_ROOT / "Assignment1_Battery"
ASSIGNMENT2_DIR = PROJECT_ROOT / "Assignment2_Audio"
ASSIGNMENT3_DIR = PROJECT_ROOT / "Assignment3_4_Gesture"

TEAM_ID = 9

BATTERY_MODEL_PATH = MODELS_DIR / "battery_model.pt"
BATTERY_CONFIG_PATH = MODELS_DIR / "battery_config.json"
BATTERY_FEATURES = ["battery_v", "temp_c", "rings_per_day", "wifi_rssi_dbm", "age_months"]

AUDIO_DATASET_PATH = ASSIGNMENT2_DIR / "team_09_dataset.npz"
AUDIO_CLASSES = ["on", "off", "stop", "go", "_unknown", "_silence"]

GESTURE_MODEL_PATH = MODELS_DIR / "gesture_ptq8.npz"
GESTURE_CLASSES = ["idle", "wave", "circle", "shake", "knock", "tilt"]

# Battery health thresholds (days_left)
BATTERY_CRITICAL_DAYS = 7.0
BATTERY_LOW_DAYS = 21.0
