"""Central configuration constants."""
import os
from datetime import date, datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FRAMES_DIR = DATA_DIR / "frames"
DB_PATH = Path(os.getenv("DRONE_DB_PATH", str(DATA_DIR / "drone_security.db")))

DRONE_ID = "DRONE-01"
SOURCE_SIMULATED = "simulated"
SOURCE_VIDEO_VLM = "video_vlm"
SOURCE_VIDEO_MOCK = "video_vlm_mock"

DEFAULT_FRAME_INTERVAL_SEC = 2.0
DEFAULT_VIDEO_LOCATION = "Unspecified"
DEFAULT_VLM_PROVIDER = os.getenv("DRONE_VLM_PROVIDER", "ollama")
DEFAULT_VLM_MODEL = os.getenv("DRONE_VLM_MODEL", "moondream")
DEFAULT_LLM_MODEL = os.getenv("DRONE_LLM_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# All sample records live on one monitoring "night shift" starting on SAMPLE_DATE.
# Events after midnight roll over to SAMPLE_DATE + 1 day (e.g. 00:01 = 2025-01-16 00:01).
SAMPLE_DATE = date(2025, 1, 15)
TIMELINE_START = datetime(2025, 1, 15, 11, 0)

# Timestamps are stored as ISO-8601 text; full datetimes sort correctly as strings.
TS_FORMAT = "%Y-%m-%dT%H:%M:%S"

ZONES = ("Main Gate", "Garage", "Parking Area", "Property Boundary")
RESTRICTED_ZONES = ("Main Gate", "Garage", "Property Boundary", "Loading Dock", "North Gate", "South Gate")
CATEGORY_VEHICLE = "vehicle"
CATEGORY_PERSON = "person"
CATEGORY_OTHER = "other"

SEVERITY_LOW = "LOW"
SEVERITY_MEDIUM = "MEDIUM"
SEVERITY_HIGH = "HIGH"
SEVERITY_CRITICAL = "CRITICAL"
ALERT_SEVERITIES = (SEVERITY_LOW, SEVERITY_MEDIUM, SEVERITY_HIGH, SEVERITY_CRITICAL)

EVENT_STATUS_NEW = "NEW"
EVENT_STATUS_ACKNOWLEDGED = "ACKNOWLEDGED"
EVENT_STATUS_RESOLVED = "RESOLVED"
EVENT_STATUSES = (EVENT_STATUS_NEW, EVENT_STATUS_ACKNOWLEDGED, EVENT_STATUS_RESOLVED)
