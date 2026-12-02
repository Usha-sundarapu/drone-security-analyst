"""Deterministic, explainable security event detection and alert management (Stage 4).

Rules operate strictly on stored SQLite records (frame descriptions, timestamps,
detected objects, and optional telemetry). No event is generated without supporting
evidence, and simulated / prerecorded records are always clearly labeled.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.config import (
    CATEGORY_PERSON,
    CATEGORY_VEHICLE,
    EVENT_STATUS_ACKNOWLEDGED,
    EVENT_STATUS_NEW,
    EVENT_STATUS_RESOLVED,
    RESTRICTED_ZONES,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
    SOURCE_SIMULATED,
    SOURCE_VIDEO_MOCK,
    SOURCE_VIDEO_VLM,
)
from src.database import Database
from src.models import SecurityEvent, parse_ts

_RESTRICTED_KEYWORDS = (
    "gate",
    "garage",
    "boundary",
    "perimeter",
    "loading dock",
    "restricted",
    "fence",
    "vault",
    "hangar",
    "warehouse",
)
_AUTHORIZED_STAFF_TERMS = (
    "security guard",
    "guardhouse",
    "maintenance worker",
    "high-visibility vest",
    "delivery person",
    "authorized staff",
    "patrol officer",
)
_CLEAR_TERMS = (
    "no activity",
    "no people or vehicles",
    "fence line clear",
    "door closed",
    "empty",
    "all clear",
)
_LOITERING_TERMS = (
    "loiter",
    "standing motionless",
    "extended period",
    "lingering",
    "waiting near",
    "looking at the entrance",
)
_INTRUSION_TERMS = (
    "unauthorized",
    "intruder",
    "trespass",
    "climbing",
    "forced",
    "breaking",
    "prowling",
)
_SUSPICIOUS_VEHICLE_TERMS = (
    "lights off",
    "far corner",
    "idling",
    "circling",
    "unmarked",
    "suspicious",
    "blocking",
    "slowly",
)
_MOVEMENT_TERMS = (
    "walking",
    "running",
    "moving",
    "climbing",
    "crossing",
    "driving",
    "creeping",
    "approaching",
    "along the",
)

# Maps Stage 1 legacy event types to Stage 4 equivalents so we do not emit duplicate alerts
# on the same frame when Stage 1 sample events are already persisted.
_EQUIVALENT_TYPES = {
    "person_loitering": {"person_loitering", "loitering"},
    "boundary_movement": {"boundary_movement", "perimeter_activity"},
}


def normalize_severity(raw: Optional[str]) -> str:
    val = (raw or "").strip().upper()
    if val in ("INFO", "LOW"):
        return SEVERITY_LOW
    if val == "MEDIUM":
        return SEVERITY_MEDIUM
    if val == "HIGH":
        return SEVERITY_HIGH
    if val == "CRITICAL":
        return SEVERITY_CRITICAL
    return SEVERITY_LOW


def source_badge(source_type: str) -> str:
    if source_type == SOURCE_VIDEO_VLM:
        return "ACTUAL VIDEO (VLM)"
    if source_type == SOURCE_VIDEO_MOCK:
        return "MOCK TEST VLM"
    if source_type == SOURCE_SIMULATED:
        return "SIMULATED DATA"
    return source_type.upper()


def _source_prefix(source_type: str) -> str:
    if source_type == SOURCE_SIMULATED:
        return "[SIMULATED]"
    if source_type == SOURCE_VIDEO_VLM:
        return "[VIDEO VLM]"
    if source_type == SOURCE_VIDEO_MOCK:
        return "[MOCK VLM]"
    return f"[{source_type.upper()}]"


def _is_nighttime(dt: datetime) -> bool:
    return dt.hour >= 22 or dt.hour < 6


def _is_post_midnight(dt: datetime) -> bool:
    return 0 <= dt.hour < 5


def _has_valid_location(location: Optional[str]) -> bool:
    if not location:
        return False
    return location.strip().lower() not in ("", "unspecified", "unknown", "none", "n/a")


def _is_restricted_location(location: Optional[str]) -> bool:
    if not _has_valid_location(location):
        return False
    loc_low = location.strip().lower()
    if any(z.lower() == loc_low for z in RESTRICTED_ZONES):
        return True
    return any(kw in loc_low for kw in _RESTRICTED_KEYWORDS)


def _deterministic_event_id(rule_key: str) -> str:
    digest = hashlib.sha1(rule_key.encode("utf-8")).hexdigest()[:10].upper()
    return f"ALT-{digest}"


def _contains_any(text: str, terms: Sequence[str]) -> List[str]:
    return [t for t in terms if t in text]


@dataclass(frozen=True)
class DetectionRunResult:
    frames_evaluated: int
    events_detected: int
    events_inserted: int
    duplicates_skipped: int
    events: Tuple[SecurityEvent, ...]


class AlertEngine:
    """Evaluates stored frames using explainable deterministic security rules."""

    def __init__(self, db: Database):
        self.db = db

    def evaluate_frames(self, frames: Optional[List[dict]] = None) -> List[SecurityEvent]:
        """Apply deterministic detection rules over stored frame records without mutating DB."""
        all_frames = frames if frames is not None else self.db.search_frames()
        if not all_frames:
            return []

        # Precompute per-location chronological frames for multi-frame temporal rules
        by_location: Dict[str, List[Tuple[datetime, dict]]] = {}
        for f in all_frames:
            loc = (f.get("location") or "").strip()
            if _has_valid_location(loc):
                by_location.setdefault(loc.lower(), []).append((parse_ts(f["timestamp"]), f))
        for entries in by_location.values():
            entries.sort(key=lambda item: item[0])

        generated: List[SecurityEvent] = []
        seen_rule_keys: set[str] = set()

        def _add(
            frame: dict,
            event_type: str,
            severity: str,
            summary: str,
            evidence_parts: Sequence[str],
        ) -> None:
            rule_key = f"{event_type}|{frame['frame_id']}"
            if rule_key in seen_rule_keys:
                return
            seen_rule_keys.add(rule_key)
            src = frame.get("source_type", SOURCE_SIMULATED)
            generated.append(
                SecurityEvent(
                    event_id=_deterministic_event_id(rule_key),
                    frame_id=frame["frame_id"],
                    timestamp=parse_ts(frame["timestamp"]),
                    location=frame["location"],
                    event_type=event_type,
                    severity=severity,
                    description=f"{_source_prefix(src)} {summary}",
                    alert_ready=True,
                    source_type=src,
                    status=EVENT_STATUS_NEW,
                    rule_key=rule_key,
                    evidence="; ".join(evidence_parts),
                )
            )

        for frame in all_frames:
            ts = parse_ts(frame["timestamp"])
            desc = frame.get("description") or ""
            desc_low = desc.lower()
            loc = frame.get("location") or ""
            loc_low = loc.lower()
            objs = frame.get("objects") or []

            has_person = any(o.get("category") == CATEGORY_PERSON for o in objs)
            has_vehicle = any(o.get("category") == CATEGORY_VEHICLE for o in objs)
            is_night = _is_nighttime(ts)
            is_restricted = _is_restricted_location(loc)
            is_clear = any(t in desc_low for t in _CLEAR_TERMS) and not objs
            is_authorized_staff = any(t in desc_low for t in _AUTHORIZED_STAFF_TERMS)

            loiter_hits = _contains_any(desc_low, _LOITERING_TERMS)
            intrusion_hits = _contains_any(desc_low, _INTRUSION_TERMS)
            susp_vehicle_hits = _contains_any(desc_low, _SUSPICIOUS_VEHICLE_TERMS)
            movement_hits = _contains_any(desc_low, _MOVEMENT_TERMS)

            # Nearby frames at the same valid location within +/- 30 or 60 min
            loc_entries = by_location.get(loc_low, [])
            nearby_person_frames = [
                other
                for other_ts, other in loc_entries
                if other["frame_id"] != frame["frame_id"]
                and abs((other_ts - ts).total_seconds()) <= 1800
                and any(o.get("category") == CATEGORY_PERSON for o in other.get("objects") or [])
                and not any(t in (other.get("description") or "").lower() for t in _AUTHORIZED_STAFF_TERMS)
            ]
            nearby_active_frames = [
                other
                for other_ts, other in loc_entries
                if other["frame_id"] != frame["frame_id"]
                and abs((other_ts - ts).total_seconds()) <= 3600
                and (other.get("objects") or [])
            ]

            # 1. Person loitering (requires explicit loitering cues OR repeated non-staff person sightings)
            if has_person and not is_authorized_staff:
                if loiter_hits:
                    sev = (
                        SEVERITY_CRITICAL
                        if (intrusion_hits and is_night)
                        else (SEVERITY_HIGH if (is_night or is_restricted) else SEVERITY_MEDIUM)
                    )
                    _add(
                        frame,
                        "person_loitering",
                        sev,
                        f"Person loitering detected at {loc}",
                        [
                            f"person detected",
                            f"loitering indicator(s): {', '.join(loiter_hits)}",
                            f"time={frame['timestamp']}",
                        ],
                    )
                elif nearby_person_frames:
                    sev = SEVERITY_HIGH if (is_night or is_restricted) else SEVERITY_MEDIUM
                    other_ids = ", ".join(o["frame_id"] for o in nearby_person_frames[:3])
                    _add(
                        frame,
                        "person_loitering",
                        sev,
                        f"Repeated person presence indicating possible loitering at {loc}",
                        [
                            "person detected across multiple frames within 30 min",
                            f"corroborating frame(s): {other_ids}",
                        ],
                    )

            # 2. Unauthorized person near restricted areas (requires valid restricted location + supporting evidence)
            if has_person and is_restricted and not is_authorized_staff:
                if intrusion_hits or is_night or loiter_hits:
                    if intrusion_hits and is_night:
                        sev = SEVERITY_CRITICAL
                    elif is_night or intrusion_hits:
                        sev = SEVERITY_HIGH
                    else:
                        sev = SEVERITY_MEDIUM
                    reasons = []
                    if intrusion_hits:
                        reasons.append(f"intrusion terms: {', '.join(intrusion_hits)}")
                    if is_night:
                        reasons.append(f"nighttime access ({ts.strftime('%H:%M')})")
                    if loiter_hits:
                        reasons.append(f"loitering indicator(s): {', '.join(loiter_hits)}")
                    _add(
                        frame,
                        "unauthorized_person_restricted_area",
                        sev,
                        f"Unverified person in restricted area ({loc})",
                        [f"restricted zone={loc}", "no authorized staff marker", *reasons],
                    )

            # 3. Suspicious vehicle presence (never triggered by a normal daytime parked vehicle alone)
            if has_vehicle:
                if (is_night and susp_vehicle_hits) or len(susp_vehicle_hits) >= 2 or (
                    intrusion_hits and susp_vehicle_hits
                ):
                    sev = SEVERITY_HIGH if (is_night and is_restricted) else SEVERITY_MEDIUM
                    reasons = [f"vehicle indicator(s): {', '.join(susp_vehicle_hits)}"]
                    if is_night:
                        reasons.append(f"nighttime ({ts.strftime('%H:%M')})")
                    _add(
                        frame,
                        "suspicious_vehicle_presence",
                        sev,
                        f"Suspicious vehicle activity at {loc}",
                        reasons,
                    )

            # 4. Movement near property boundaries (requires boundary context + entity + movement)
            is_boundary_ctx = any(w in loc_low for w in ("boundary", "perimeter", "fence")) or any(
                w in desc_low for w in ("boundary fence", "fence line", "perimeter")
            )
            if is_boundary_ctx and not is_clear and (has_person or has_vehicle) and movement_hits:
                if intrusion_hits and is_night:
                    sev = SEVERITY_CRITICAL
                elif is_night:
                    sev = SEVERITY_HIGH
                else:
                    sev = SEVERITY_MEDIUM
                _add(
                    frame,
                    "boundary_movement",
                    sev,
                    f"Movement detected near property boundary ({loc})",
                    [
                        f"boundary context at {loc}",
                        f"movement indicator(s): {', '.join(movement_hits)}",
                        f"objects={len(objs)}",
                    ],
                )

            # 5. Unusual activity during nighttime (excludes routine clear checks & authorized guard duty)
            if is_night and not is_clear and not is_authorized_staff and objs:
                if not _is_routine_night_scene(desc_low):
                    sev = SEVERITY_HIGH if (_is_post_midnight(ts) and has_person) else SEVERITY_MEDIUM
                    obj_names = ", ".join(o["name"] for o in objs)
                    _add(
                        frame,
                        "nighttime_unusual_activity",
                        sev,
                        f"Unusual nighttime activity at {loc} ({obj_names})",
                        [f"nighttime timestamp={frame['timestamp']}", f"detected: {obj_names}"],
                    )

            # 6. Multiple detections in a restricted location (requires valid restricted loc + >=2 detections)
            if is_restricted and not is_clear and objs:
                if len(objs) >= 2:
                    sev = SEVERITY_HIGH if is_night else (SEVERITY_MEDIUM if has_person and has_vehicle else SEVERITY_LOW)
                    _add(
                        frame,
                        "multiple_detections_restricted",
                        sev,
                        f"Multiple objects ({len(objs)}) detected in restricted area ({loc})",
                        [
                            f"restricted zone={loc}",
                            f"objects={', '.join(o['name'] for o in objs)}",
                        ],
                    )
                elif nearby_active_frames:
                    sev = SEVERITY_HIGH if is_night else SEVERITY_LOW
                    corrob = ", ".join(o["frame_id"] for o in nearby_active_frames[:3])
                    _add(
                        frame,
                        "multiple_detections_restricted",
                        sev,
                        f"Multiple detections within 60 min in restricted area ({loc})",
                        [f"restricted zone={loc}", f"related frame(s): {corrob}"],
                    )

        return generated

    def run_detection(self, frames: Optional[List[dict]] = None) -> DetectionRunResult:
        """Evaluate frames and persist new non-duplicate alerts into SQLite."""
        target_frames = frames if frames is not None else self.db.search_frames()
        candidates = self.evaluate_frames(target_frames)

        existing = self.db.get_events()
        existing_rule_keys = {e.get("rule_key") for e in existing if e.get("rule_key")}
        existing_by_frame: Dict[str, set[str]] = {}
        for e in existing:
            existing_by_frame.setdefault(e["frame_id"], set()).add((e.get("event_type") or "").lower())

        to_insert: List[SecurityEvent] = []
        skipped = 0
        for ev in candidates:
            if ev.rule_key in existing_rule_keys:
                skipped += 1
                continue
            equiv = _EQUIVALENT_TYPES.get(ev.event_type, {ev.event_type})
            if existing_by_frame.get(ev.frame_id, set()) & equiv:
                skipped += 1
                continue
            to_insert.append(ev)

        inserted = self.db.insert_security_events(to_insert)
        skipped += len(to_insert) - inserted
        return DetectionRunResult(
            frames_evaluated=len(target_frames),
            events_detected=len(candidates),
            events_inserted=inserted,
            duplicates_skipped=skipped,
            events=tuple(candidates),
        )

    # ---- query / lifecycle / dashboard helpers ----
    def get_alerts(
        self,
        severity: Optional[str] = None,
        status: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        location: Optional[str] = None,
        source_type: Optional[str] = None,
        alert_ready_only: bool = True,
    ) -> List[dict]:
        rows = self.db.get_events(
            alert_ready_only=alert_ready_only,
            location=location,
            severity=severity,
            status=status,
            start=start,
            end=end,
            source_type=source_type,
        )
        for r in rows:
            r["severity_normalized"] = normalize_severity(r.get("severity"))
            r["status"] = (r.get("status") or EVENT_STATUS_NEW).upper()
            r["source_label"] = source_badge(r.get("source_type", SOURCE_SIMULATED))
        return rows

    def acknowledge_alert(self, event_id: str) -> bool:
        return self.db.update_event_status(event_id, EVENT_STATUS_ACKNOWLEDGED)

    def resolve_alert(self, event_id: str) -> bool:
        return self.db.update_event_status(event_id, EVENT_STATUS_RESOLVED)

    def get_dashboard_data(self) -> dict:
        """Return structured metrics, recent frames, alerts, and chronological timeline."""
        frames = self.db.search_frames()
        all_events = self.get_alerts(alert_ready_only=False)
        alerts = [e for e in all_events if e.get("alert_ready")]
        active_alerts = [e for e in alerts if e["status"] != EVENT_STATUS_RESOLVED]
        high_priority = [
            e
            for e in active_alerts
            if e["severity_normalized"] in (SEVERITY_HIGH, SEVERITY_CRITICAL)
        ]

        sim_count = sum(1 for f in frames if f.get("source_type") == SOURCE_SIMULATED)
        vid_count = sum(1 for f in frames if f.get("source_type") == SOURCE_VIDEO_VLM)
        mock_count = sum(1 for f in frames if f.get("source_type") == SOURCE_VIDEO_MOCK)

        return {
            "metrics": {
                "total_frames": len(frames),
                "simulated_frames": sim_count,
                "video_frames": vid_count,
                "mock_frames": mock_count,
                "total_events": len(all_events),
                "active_alerts": len(active_alerts),
                "high_priority_alerts": len(high_priority),
                "new_alerts": sum(1 for a in alerts if a["status"] == EVENT_STATUS_NEW),
                "acknowledged_alerts": sum(1 for a in alerts if a["status"] == EVENT_STATUS_ACKNOWLEDGED),
                "resolved_alerts": sum(1 for a in alerts if a["status"] == EVENT_STATUS_RESOLVED),
            },
            "frames": frames,
            "recent_frames": list(reversed(frames[-12:])),
            "alerts": alerts,
            "event_history": all_events,
        }


def _is_routine_night_scene(desc_low: str) -> bool:
    return any(t in desc_low for t in ("routine patrol", "authorized", "scheduled check"))
