"""Data models shared by every module."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple

from src.config import SOURCE_SIMULATED, TS_FORMAT


def format_ts(dt: datetime) -> str:
    return dt.strftime(TS_FORMAT)


def parse_ts(text: str) -> datetime:
    return datetime.strptime(text, TS_FORMAT)


@dataclass(frozen=True)
class TelemetryRecord:
    telemetry_id: str
    timestamp: datetime
    drone_id: str
    latitude: float
    longitude: float
    altitude_m: float
    speed_mps: float
    zone: str
    source_type: str = SOURCE_SIMULATED


@dataclass(frozen=True)
class DetectedObject:
    name: str
    category: str  # "vehicle" | "person" | "other"
    confidence: Optional[float] = None


@dataclass(frozen=True)
class FrameRecord:
    frame_id: str
    timestamp: datetime
    location: str
    description: str
    objects: Tuple[DetectedObject, ...]
    telemetry_id: Optional[str] = None
    source_type: str = SOURCE_SIMULATED
    frame_path: Optional[str] = None
    video_file: Optional[str] = None


@dataclass(frozen=True)
class SecurityEvent:
    event_id: str
    frame_id: str
    timestamp: datetime
    location: str
    event_type: str
    severity: str  # LOW | MEDIUM | HIGH | CRITICAL
    description: str
    alert_ready: bool
    source_type: str = SOURCE_SIMULATED
    status: str = "NEW"
    rule_key: Optional[str] = None
    evidence: Optional[str] = None
