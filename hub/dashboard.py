"""Interactive Streamlit Demonstration Dashboard for the Multi-Modal Edge AI Smart Doorbell."""
import sys
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run hub/dashboard.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from hub.board_check import check_board
from hub.logger import save_json_result, utc_timestamp
from hub.main import DEFAULT_BATTERY_READING, SmartDoorbellHub
from hub.schemas import IntegratedRunResult
import uuid


st.set_page_config(
    page_title="Smart Doorbell AI Hub — Team 9 OPTIMA",
    page_icon="🔔",
    layout="wide",
)


@st.cache_resource
def load_hub() -> SmartDoorbellHub:
    return SmartDoorbellHub()


hub = load_hub()
status = hub.status()

st.title("Multi-Modal Edge AI Smart Doorbell — Team 9 (OPTIMA)")
st.caption(
    "Integrated prototype combining Battery Intelligence (PyTorch MLP), "
    "Audio Command Recognition (Log-Mel Nearest-Centroid), and "
    "Gesture Recognition (PTQ8 Int8 MLP) — Laptop Demonstration Mode (Dataset / Simulated Sensor Inputs)."
)

# Sidebar: System & Hardware Status
with st.sidebar:
    st.header("System Status")
    st.write(f"Battery Model: {'Loaded' if status['battery_loaded'] else 'ERROR: ' + str(status['battery_error'])}")
    st.write(f"Audio Model: {'Loaded' if status['audio_loaded'] else 'ERROR: ' + str(status['audio_error'])}")
    st.write(f"Gesture Model: {'Loaded' if status['gesture_loaded'] else 'ERROR: ' + str(status['gesture_error'])}")
    st.divider()
    st.subheader("ESP32-S3 Hardware Check")
    port_override = st.text_input("Optional COM Port (blank = auto-scan)", value="")
    if st.button("Check ESP32-S3 Board"):
        bc = check_board(port=port_override.strip() or None)
        save_json_result(bc, "board_check.json")
        if bc.board_connected:
            st.success(f"Connected on {bc.selected_port}: {bc.firmware_identifier}")
        else:
            st.warning(f"Not connected: {bc.error}")
            st.caption("Saved honest result to results/board_check.json")

tab_dash, tab_bat, tab_aud, tab_ges = st.tabs(
    ["Integrated Dashboard", "1. Battery Module", "2. Audio Module", "3. Gesture Module"]
)

# --- Tab 2: Battery ---
with tab_bat:
    st.subheader("Battery Intelligence (Assignment 1 — PyTorch 5→32→32→1)")
    if not status["battery_loaded"]:
        st.error(status["battery_error"])
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        bat_v = c1.number_input("Battery Voltage (V)", min_value=0.1, max_value=5.0, value=DEFAULT_BATTERY_READING["battery_v"], step=0.05)
        temp_c = c2.number_input("Temperature (°C)", min_value=-40.0, max_value=85.0, value=DEFAULT_BATTERY_READING["temp_c"], step=1.0)
        rings = c3.number_input("Rings / Day", min_value=0.0, max_value=200.0, value=DEFAULT_BATTERY_READING["rings_per_day"], step=1.0)
        rssi = c4.number_input("Wi-Fi RSSI (dBm)", min_value=-100.0, max_value=-1.0, value=DEFAULT_BATTERY_READING["wifi_rssi_dbm"], step=1.0)
        age = c5.number_input("Battery Age (months)", min_value=0.0, max_value=120.0, value=DEFAULT_BATTERY_READING["age_months"], step=1.0)

        reading = {
            "battery_v": bat_v,
            "temp_c": temp_c,
            "rings_per_day": rings,
            "wifi_rssi_dbm": rssi,
            "age_months": age,
        }
        if st.button("Run Battery Prediction"):
            res = hub.run_battery(reading)
            if res.status == "success":
                days = res.prediction["days_left"]
                health = res.prediction["health_status"]
                st.metric("Predicted Battery Life", f"{days} days", delta=health)
                st.info(f"Explanation: Model predicts {days} days remaining ({health} threshold; val MAE = {res.prediction['model_val_mae_days']} days).")
                save_json_result(
                    IntegratedRunResult(
                        run_id=f"bat_{uuid.uuid4().hex[:8]}",
                        timestamp=utc_timestamp(),
                        execution_mode="laptop_demo",
                        battery=res,
                    ),
                    "run_battery_demo.json",
                )
            else:
                st.error(res.error)

# --- Tab 3: Audio ---
with tab_aud:
    st.subheader("Audio Command Recognition (Assignment 2 — Log-Mel Nearest-Centroid)")
    st.caption("Input source: Team 9 pre-extracted dataset sample (`team_09_dataset.npz`), not a live microphone.")
    if not status["audio_loaded"]:
        st.error(status["audio_error"])
    else:
        samples = hub.audio.list_samples()
        test_samples = [s for s in samples if s["split"] == "test"]
        sample_labels = [f"Clip {s['clip_id']} — true: {s['label']} ({s['split']})" for s in test_samples]
        sel_aud_idx = st.selectbox("Select Held-Out Audio Test Sample", range(len(test_samples)), format_func=lambda i: sample_labels[i])
        chosen_clip_id = test_samples[sel_aud_idx]["clip_id"]
        if st.button("Run Audio Prediction"):
            res = hub.run_audio_clip(chosen_clip_id)
            if res.status == "success":
                p = res.prediction
                st.metric("Predicted Audio Command", p["predicted_class"], delta=f"Confidence: {p['confidence']*100:.1f}%")
                st.write(f"True label: `{p['true_label']}` | Match: `{p['is_correct']}` | Input source: `{res.input_source}`")
                st.bar_chart(p["centroid_distances"])
                save_json_result(
                    IntegratedRunResult(
                        run_id=f"aud_{uuid.uuid4().hex[:8]}",
                        timestamp=utc_timestamp(),
                        execution_mode="laptop_demo",
                        audio=res,
                    ),
                    "run_audio_demo.json",
                )
            else:
                st.error(res.error)

# --- Tab 4: Gesture ---
with tab_ges:
    st.subheader("Gesture Recognition (Assignments 3 & 4 — PTQ8 Int8 MLP)")
    st.caption("Input source: Team 9 synthetic 6-axis IMU test window (`team_motion.py`), not a live IMU.")
    if not status["gesture_loaded"]:
        st.error(status["gesture_error"])
    else:
        g_samples = hub.gesture.list_test_samples()
        g_labels = [f"Test #{s['test_index']} (wid={s['window_id']}) — true: {s['label']}" for s in g_samples]
        sel_ges_idx = st.selectbox("Select Held-Out Gesture Test Window", range(len(g_samples)), format_func=lambda i: g_labels[i])
        if st.button("Run Gesture Prediction"):
            res = hub.run_gesture_sample(sel_ges_idx)
            if res.status == "success":
                p = res.prediction
                st.metric("Predicted Gesture", p["predicted_class"], delta=f"Confidence: {p['confidence']*100:.1f}%")
                st.write(f"Model: `{p['model_name']}` ({p['weight_bits']}-bit) | True label: `{p['true_label']}` | Match: `{p['is_correct']}`")
                st.bar_chart(p["scores"])
                save_json_result(
                    IntegratedRunResult(
                        run_id=f"ges_{uuid.uuid4().hex[:8]}",
                        timestamp=utc_timestamp(),
                        execution_mode="laptop_demo",
                        gesture=res,
                    ),
                    "run_gesture_demo.json",
                )
            else:
                st.error(res.error)

# --- Tab 1: Integrated Dashboard ---
with tab_dash:
    st.subheader("Complete Multi-Modal Smart Doorbell Demonstration")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**1. Battery Inputs**")
        d_bat_v = st.number_input("Voltage (V)", 0.1, 5.0, DEFAULT_BATTERY_READING["battery_v"], 0.05, key="d_v")
        d_temp = st.number_input("Temp (°C)", -40.0, 85.0, DEFAULT_BATTERY_READING["temp_c"], 1.0, key="d_t")
        d_rings = st.number_input("Rings/Day", 0.0, 200.0, DEFAULT_BATTERY_READING["rings_per_day"], 1.0, key="d_r")
        d_rssi = st.number_input("Wi-Fi RSSI (dBm)", -100.0, -1.0, DEFAULT_BATTERY_READING["wifi_rssi_dbm"], 1.0, key="d_w")
        d_age = st.number_input("Age (months)", 0.0, 120.0, DEFAULT_BATTERY_READING["age_months"], 1.0, key="d_a")

    with col2:
        st.markdown("**2. Audio Sample (Dataset)**")
        if status["audio_loaded"]:
            aud_opts = [s for s in hub.audio.list_samples() if s["split"] == "test"]
            d_aud_sel = st.selectbox(
                "Audio Clip",
                range(len(aud_opts)),
                format_func=lambda i: f"Clip {aud_opts[i]['clip_id']} ({aud_opts[i]['label']})",
                key="d_aud",
            )
            d_clip_id = aud_opts[d_aud_sel]["clip_id"]
        else:
            d_clip_id = 0
            st.error("Audio unavailable")

    with col3:
        st.markdown("**3. Gesture Sample (Dataset)**")
        if status["gesture_loaded"]:
            ges_opts = hub.gesture.list_test_samples()
            d_ges_sel = st.selectbox(
                "Gesture Window",
                range(len(ges_opts)),
                format_func=lambda i: f"Test #{ges_opts[i]['test_index']} ({ges_opts[i]['label']})",
                key="d_ges",
            )
        else:
            d_ges_sel = 0
            st.error("Gesture unavailable")

    if st.button("RUN COMPLETE SMART DOORBELL DEMO", type="primary", use_container_width=True):
        reading = {
            "battery_v": d_bat_v,
            "temp_c": d_temp,
            "rings_per_day": d_rings,
            "wifi_rssi_dbm": d_rssi,
            "age_months": d_age,
        }
        result = hub.run_complete(
            battery_reading=reading,
            audio_clip_id=d_clip_id,
            gesture_test_index=d_ges_sel,
            execution_mode="laptop_demo",
        )
        out_path = save_json_result(result, "run_complete_demo.json")

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Battery", f"{result.battery.prediction.get('days_left', 'ERR')} d", result.battery.prediction.get("health_status"))
        m2.metric("Audio", result.audio.prediction.get("predicted_class", "ERR"), f"{result.audio.prediction.get('confidence', 0)*100:.1f}%")
        m3.metric("Gesture", result.gesture.prediction.get("predicted_class", "ERR"), f"{result.gesture.prediction.get('confidence', 0)*100:.1f}%")
        m4.metric("Doorbell Action", result.decision.action, result.decision.priority.upper())

        st.success(f"**Decision ({result.decision.rule_id}):** {result.decision.reason} | Battery Advisory: {result.decision.battery_advisory}")
        st.caption(f"Saved run result to `{out_path}`")
        with st.expander("View Full JSON Output"):
            st.json(result.model_dump())
