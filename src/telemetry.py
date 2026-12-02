"""Deterministic drone telemetry simulation."""
from __future__ import annotations

import random
from datetime import datetime

from src.config import DRONE_ID
from src.models import TelemetryRecord

# zone -> (latitude, longitude, nominal altitude in metres)
ZONE_ANCHORS = {
    "Main Gate": (37.774900, -122.419400, 18.0),
    "Garage": (37.774650, -122.419050, 15.0),
    "Parking Area": (37.774800, -122.418700, 22.0),
    "Property Boundary": (37.775200, -122.419800, 28.0),
}


class TelemetrySimulator:
    """Produces reproducible telemetry: same (timestamp, zone, seed) -> same values."""

    def __init__(self, seed: int = 42, drone_id: str = DRONE_ID):
        self.seed = seed
        self.drone_id = drone_id

    def record_for(self, telemetry_id: str, timestamp: datetime, zone: str) -> TelemetryRecord:
        if zone not in ZONE_ANCHORS:
            raise ValueError(f"Unknown zone: {zone}")
        lat0, lon0, alt0 = ZONE_ANCHORS[zone]
        rng = random.Random(f"{self.seed}|{timestamp.isoformat()}|{zone}")
        patrolling = zone == "Property Boundary"
        speed = rng.uniform(3.0, 5.0) if patrolling else rng.uniform(0.0, 0.6)
        return TelemetryRecord(
            telemetry_id=telemetry_id,
            timestamp=timestamp,
            drone_id=self.drone_id,
            latitude=round(lat0 + rng.uniform(-0.00005, 0.00005), 6),
            longitude=round(lon0 + rng.uniform(-0.00005, 0.00005), 6),
            altitude_m=round(alt0 + rng.uniform(-1.5, 1.5), 1),
            speed_mps=round(speed, 1),
            zone=zone,
        )
