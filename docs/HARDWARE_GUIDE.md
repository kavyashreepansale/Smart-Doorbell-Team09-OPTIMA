# Hardware Guide — ESP32-S3-N16R8

## 1. Board Specifications
- **Board:** ESP32-S3-DevKitC-1 N16R8
- **CPU:** Dual-core Xtensa LX7 @ 240 MHz (with AI/SIMD vector extensions)
- **Flash:** 16 MB (128 Mb)
- **PSRAM:** 8 MB OPI PSRAM
- **Internal SRAM:** ~512 KB (~300 KB free for application)
- **USB Ports:** Native USB CDC (fast streaming) + CH343 USB-UART bridge (flashing/serial)

## 2. Arduino IDE Settings

| Setting | Value for Gesture (`Smart_Doorbell_ESP32`) | Value for Audio (`audio_original`) |
|---|---|---|
| **Board** | `ESP32S3 Dev Module` | `ESP32S3 Dev Module` |
| **USB CDC On Boot** | `Enabled` | `Enabled` |
| **PSRAM** | `OPI PSRAM` | `OPI PSRAM` |
| **Flash Size** | `16MB (128Mb)` | `16MB (128Mb)` |
| **Partition Scheme** | Default | `Custom` (uses `partitions.csv`) |
| **Upload Speed** | `921600` | `921600` |

## 3. Firmware Selection Procedure
Because the Audio sketch and Gesture sketch use incompatible binary `STREAM` protocols (`'F'`/`'S'` vs `'P'`) and flash partition schemes, they are flashed one at a time:
1. **For On-Board Gesture Inference (Primary Demo):** Open `firmware/Smart_Doorbell_ESP32/Smart_Doorbell_ESP32.ino` and upload.
2. **For On-Board Audio Feature Extraction:** Open `firmware/audio_original/doorbell_board_starter.ino` and upload.

## 4. Missing External Sensors
- No external I2S microphone or MPU6050 IMU is currently wired to the board.
- Both sketches receive streamed sample frames from the laptop over USB/UART serial.
- Adding a physical I2S mic (e.g., INMP441) and I2C IMU (e.g., MPU6050) would enable standalone battery-powered sensing without a laptop.
