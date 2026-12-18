"""Genuine ESP32-S3 serial board check utility (never fabricates connections)."""
import time
from typing import Optional

import serial
import serial.tools.list_ports

from hub.logger import save_json_result, utc_timestamp
from hub.schemas import BoardCheckResult


def check_board(port: Optional[str] = None, baud: int = 115200, timeout: float = 2.0) -> BoardCheckResult:
    """Scan COM ports and attempt a genuine PING/INFO handshake with an ESP32-S3."""
    ports = list(serial.tools.list_ports.comports())
    detected = [
        {"device": p.device, "description": p.description or "", "hwid": p.hwid or ""}
        for p in ports
    ]

    # Filter out Bluetooth virtual serial links unless user explicitly specified a port
    candidates = (
        [port]
        if port
        else [
            p.device
            for p in ports
            if "bluetooth" not in (p.description or "").lower()
            and "bthenum" not in (p.hwid or "").lower()
        ]
    )

    if not candidates:
        return BoardCheckResult(
            timestamp=utc_timestamp(),
            board_connected=False,
            detected_ports=detected,
            selected_port=None,
            command_used="PING / INFO",
            response_received=None,
            firmware_identifier=None,
            error=(
                "No ESP32-S3 USB/UART COM port detected. "
                f"Detected ports: {[d['device'] + ' (' + d['description'] + ')' for d in detected]}"
                if detected
                else "No serial ports detected on this computer."
            ),
        )

    last_err = None
    for dev in candidates:
        try:
            with serial.Serial(dev, baudrate=baud, timeout=timeout) as ser:
                time.sleep(0.25)
                ser.reset_input_buffer()
                ser.write(b"PING\n")
                ping_resp = ser.readline().decode(errors="replace").strip()
                ser.write(b"INFO\n")
                info_resp = ser.readline().decode(errors="replace").strip()
                if ping_resp == "PONG" or info_resp:
                    return BoardCheckResult(
                        timestamp=utc_timestamp(),
                        board_connected=True,
                        detected_ports=detected,
                        selected_port=dev,
                        command_used="PING / INFO",
                        response_received=f"PING->{ping_resp} | INFO->{info_resp}",
                        firmware_identifier=info_resp or ping_resp,
                        error=None,
                    )
                last_err = f"Port {dev} opened but returned empty response to PING/INFO."
        except Exception as exc:
            last_err = f"Failed to communicate on {dev}: {exc}"

    return BoardCheckResult(
        timestamp=utc_timestamp(),
        board_connected=False,
        detected_ports=detected,
        selected_port=candidates[0],
        command_used="PING / INFO",
        response_received=None,
        firmware_identifier=None,
        error=last_err or "Board did not respond.",
    )


if __name__ == "__main__":
    res = check_board()
    path = save_json_result(res, "board_check.json")
    print(f"Saved {path}: connected={res.board_connected}, error={res.error}")
