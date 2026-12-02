"""Simulated sample dataset (telemetry + frame descriptions + events).

NOTE: Everything here is SIMULATED. No VLM or object detector produced these records.
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Tuple

from src.config import CATEGORY_PERSON, CATEGORY_VEHICLE, SOURCE_SIMULATED
from src.models import DetectedObject, FrameRecord, SecurityEvent, TelemetryRecord
from src.telemetry import TelemetrySimulator

V, P = CATEGORY_VEHICLE, CATEGORY_PERSON


def _obj(name: str, cat: str) -> DetectedObject:
    return DetectedObject(name, cat)


# (timestamp, zone, frame description, objects, optional event)
# event = (event_type, severity, description, alert_ready)
_SPECS = [
    (datetime(2025, 1, 15, 11, 15), "Main Gate",
     "White sedan stopped at the main gate barrier, driver window down",
     [_obj("white sedan", V), _obj("driver", P)], None),
    (datetime(2025, 1, 15, 11, 40), "Parking Area",
     "Two parked cars in the visitor parking area, no movement",
     [_obj("silver Toyota Camry", V), _obj("red Honda Civic", V)], None),
    (datetime(2025, 1, 15, 12, 0), "Garage",
     "Blue Ford F150 spotted at garage, parked in front of the left bay door",
     [_obj("Blue Ford F150", V)],
     ("vehicle_sighting", "info", "Blue Ford F150 spotted at garage", False)),
    (datetime(2025, 1, 15, 12, 30), "Garage",
     "Maintenance worker in a high-visibility vest walking beside the garage",
     [_obj("maintenance worker", P)], None),
    (datetime(2025, 1, 15, 14, 20), "Property Boundary",
     "North fence line clear, no people or vehicles visible",
     [], None),
    (datetime(2025, 1, 15, 18, 45), "Parking Area",
     "White delivery van unloading boxes, one person carrying a package",
     [_obj("white delivery van", V), _obj("delivery person", P)], None),
    (datetime(2025, 1, 15, 22, 30), "Main Gate",
     "Security guard standing at the main gate guardhouse",
     [_obj("security guard", P)], None),
    (datetime(2025, 1, 15, 23, 50), "Parking Area",
     "Black SUV parked in the far corner of the parking area, lights off",
     [_obj("black SUV", V)], None),
    (datetime(2025, 1, 16, 0, 1), "Main Gate",
     "Person standing motionless near the main gate for an extended period, looking at the entrance",
     [_obj("person", P)],
     ("loitering", "high", "Person loitering at main gate", True)),
    (datetime(2025, 1, 16, 0, 20), "Property Boundary",
     "Person walking slowly along the east boundary fence",
     [_obj("person", P)],
     ("perimeter_activity", "medium", "Person walking along property boundary after midnight", True)),
    (datetime(2025, 1, 16, 0, 45), "Garage",
     "Garage door closed, no activity around the building",
     [], None),
]


def build_sample_dataset() -> Tuple[List[TelemetryRecord], List[FrameRecord], List[SecurityEvent]]:
    sim = TelemetrySimulator()
    telemetry: List[TelemetryRecord] = []
    frames: List[FrameRecord] = []
    events: List[SecurityEvent] = []
    for i, (ts, zone, desc, objs, ev) in enumerate(_SPECS, start=1):
        tel = sim.record_for(f"TEL-{i:04d}", ts, zone)
        frame = FrameRecord(
            frame_id=f"FRM-{i:04d}", timestamp=ts, location=zone, description=desc,
            objects=tuple(objs), telemetry_id=tel.telemetry_id, source_type=SOURCE_SIMULATED,
        )
        telemetry.append(tel)
        frames.append(frame)
        if ev:
            etype, sev, edesc, alert = ev
            events.append(SecurityEvent(
                event_id=f"EVT-{len(events) + 1:04d}", frame_id=frame.frame_id, timestamp=ts,
                location=zone, event_type=etype, severity=sev, description=edesc,
                alert_ready=alert, source_type=SOURCE_SIMULATED,
            ))
    return telemetry, frames, events
