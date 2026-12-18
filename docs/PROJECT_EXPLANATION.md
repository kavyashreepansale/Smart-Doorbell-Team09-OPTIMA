# Project Explanation (Plain-Language Summary)

A traditional doorbell only has a single physical button: it cannot tell whether a visitor is knocking, waving, asking to leave a message, or whether the doorbell's own battery is about to die.

This project upgrades a standard doorbell into a **Multi-Modal Edge AI Smart Doorbell** by combining three lightweight AI models:
1. **Battery Intelligence (Assignment 1):** Predicts how many days of battery life remain based on voltage, temperature, usage frequency, Wi-Fi signal strength, and battery age.
2. **Audio Command Recognition (Assignment 2):** Listens to 1-second audio clips using 40-band log-mel spectrograms and classifies voice commands (`on`, `off`, `stop`, `go`, `_unknown`, `_silence`).
3. **Gesture Recognition (Assignments 3 & 4):** Classifies 2-second 6-axis motion windows (`idle`, `wave`, `circle`, `shake`, `knock`, `tilt`) using an 8-bit quantized neural network (`PTQ8`) designed to fit inside the ESP32-S3 microcontroller's SRAM.

The **Integration Hub (`hub/`)** runs all three models, validates inputs, applies an explainable rule-based **Decision Engine**, displays the results in a **Streamlit Dashboard**, and logs every run to `results/run_*.json`.
