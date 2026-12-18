# System Architecture & Decision Rules

## 1. High-Level Multi-Modal Architecture

```mermaid
flowchart TD
    A[Doorbell Inputs: Battery Telemetry, Audio Clip/Waveform, 6-Axis IMU Window] --> B[hub/main.py: SmartDoorbellHub]
    B --> C[BatteryModule: PyTorch 5->32->32->1]
    B --> D[AudioModule: 40-Band Log-Mel + Nearest Centroid]
    B --> E[GestureModule: PTQ8 Int8 MLP 600->64->32->6]
    C --> F[DecisionEngine: Explainable Rule Table]
    D --> F
    E --> F
    F --> G[Doorbell Action + Priority + Battery Advisory]
    F --> H[JSON Logger: results/run_*.json]
    B --> I[Streamlit Dashboard: hub/dashboard.py]
    B -.->|Optional USB/UART Serial| J[ESP32-S3-N16R8 Board]
```

## 2. Decision Engine Rule Table (`hub/decision_engine.py`)

| Rule ID | Condition | Output Action | Priority | Meaning |
|---|---|---|---|---|
| `RULE_00_MODULE_FAILURE` | Any module `status != "success"` | `SYSTEM_DEGRADED` | `critical` | Safe fallback when a model/input fails |
| `RULE_01_DO_NOT_DISTURB` | Audio in `{"stop", "off"}` OR Gesture == `"tilt"` | `DO_NOT_DISTURB` | `silent` | Owner/visitor requested quiet mode |
| `RULE_02_CRITICAL_BATTERY` | `days_left < 7.0` | `LOW_BATTERY_ALERT` | `critical` | Eco-mode active; alert owner to recharge |
| `RULE_03_URGENT_SHAKE` | Gesture == `"shake"` | `URGENT_ALERT` | `high` | Urgent visitor attention requested |
| `RULE_04_MULTIMODAL_RING` | Audio in `{"on", "go"}` AND Gesture in `{"wave", "knock"}` | `RING_AND_WELCOME` | `high` | Strong multi-modal confirmation |
| `RULE_05_GESTURE_RING` | Gesture in `{"wave", "knock"}` | `RING_DOORBELL` | `normal` | Standard visitor ring |
| `RULE_06_CIRCLE_MESSAGE` | Gesture == `"circle"` | `RECORD_MESSAGE` | `normal` | Prompt visitor to leave a message |
| `RULE_07_VOICE_WAKE` | Audio in `{"on", "go"}` | `ACTIVATE_GREETING` | `normal` | Wake doorbell via voice command |
| `RULE_08_STANDBY` | Otherwise (`idle` + `_silence`/`_unknown`) | `STANDBY` | `normal` | No active visitor event |
