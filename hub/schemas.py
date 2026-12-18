"""Pydantic schemas for input validation and standardized JSON outputs."""
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class BatteryInput(BaseModel):
    battery_v: float = Field(gt=0.0, le=5.0, description="Battery voltage in Volts (0, 5.0]")
    temp_c: float = Field(ge=-40.0, le=85.0, description="Temperature in Celsius [-40, 85]")
    rings_per_day: float = Field(ge=0.0, le=200.0, description="Doorbell rings per day [0, 200]")
    wifi_rssi_dbm: float = Field(ge=-100.0, lt=0.0, description="Wi-Fi RSSI in dBm [-100, 0)")
    age_months: float = Field(ge=0.0, le=120.0, description="Battery age in months [0, 120]")


class BatteryResult(BaseModel):
    input: Dict[str, float]
    prediction: Dict[str, Any]
    status: Literal["success", "failure"]
    error: Optional[str] = None


class AudioResult(BaseModel):
    input_source: str
    prediction: Dict[str, Any]
    status: Literal["success", "failure"]
    error: Optional[str] = None


class GestureResult(BaseModel):
    input_source: str
    prediction: Dict[str, Any]
    status: Literal["success", "failure"]
    error: Optional[str] = None


class DecisionOutput(BaseModel):
    action: str
    priority: Literal["normal", "high", "critical", "silent"]
    battery_advisory: str
    reason: str
    rule_id: str


class IntegratedRunResult(BaseModel):
    run_id: str
    timestamp: str
    execution_mode: str
    battery: Optional[BatteryResult] = None
    audio: Optional[AudioResult] = None
    gesture: Optional[GestureResult] = None
    decision: Optional[DecisionOutput] = None


class BoardCheckResult(BaseModel):
    timestamp: str
    board_connected: bool
    detected_ports: List[Dict[str, str]]
    selected_port: Optional[str] = None
    command_used: Optional[str] = None
    response_received: Optional[str] = None
    firmware_identifier: Optional[str] = None
    error: Optional[str] = None
