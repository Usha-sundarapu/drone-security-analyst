"""Frame indexing and search layer on top of the database.

Later stages (OpenCV + VLM) will call `load_records` with real frame records.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta
from typing import Dict, Iterable, List, Optional

from src.config import CATEGORY_PERSON, CATEGORY_VEHICLE, SAMPLE_DATE, TIMELINE_START
from src.database import Database, tokenize
from src.models import FrameRecord, SecurityEvent, TelemetryRecord
from src.simulator import build_sample_dataset

_STOPWORDS = {"the", "a", "an", "at", "near", "in", "of", "around", "by", "to", "on", "spotted"}


def resolve_time_of_day(hhmm: str) -> datetime:
    """Map 'HH:MM' onto the sample timeline. Times before the timeline start (e.g. 00:01)
    belong to the NEXT calendar day, i.e. after midnight."""
    hour, minute = (int(p) for p in hhmm.split(":"))
    dt = datetime.combine(SAMPLE_DATE, time(hour, minute))
    return dt + timedelta(days=1) if dt < TIMELINE_START else dt


def sample_midnight() -> datetime:
    """The midnight boundary of the sample night (2025-01-16 00:00)."""
    return datetime.combine(SAMPLE_DATE + timedelta(days=1), time(0, 0))


class FrameIndexer:
    def __init__(self, db: Database):
        self.db = db

    # ---- setup / loading ----
    def initialize(self) -> None:
        self.db.init_schema()

    def load_records(self, telemetry: Iterable[TelemetryRecord], frames: Iterable[FrameRecord],
                     events: Iterable[SecurityEvent] = ()) -> Dict[str, int]:
        return self.db.load_dataset(telemetry, frames, events)

    def load_sample_data(self) -> Dict[str, int]:
        telemetry, frames, events = build_sample_dataset()
        return self.load_records(telemetry, frames, events)

    # ---- searches ----
    def search_by_object(self, query: str, limit: Optional[int] = None) -> List[dict]:
        tokens = [t for t in tokenize(query) if t not in _STOPWORDS]
        return self.db.search_frames(tokens=tokens, limit=limit)

    def search_by_location(self, location: str) -> List[dict]:
        return self.db.search_frames(location=location)

    def search_by_time_range(self, start: datetime, end: datetime) -> List[dict]:
        if end < start:
            raise ValueError("end must not be before start")
        return self.db.search_frames(start=start, end=end)

    def search_around(self, center: datetime, minutes: int = 30) -> List[dict]:
        delta = timedelta(minutes=minutes)
        return self.search_by_time_range(center - delta, center + delta)

    def search_around_midnight(self, minutes: int = 30) -> List[dict]:
        return self.search_around(sample_midnight(), minutes)

    def search_at_time(self, hhmm: str, minutes: int = 5) -> List[dict]:
        return self.search_around(resolve_time_of_day(hhmm), minutes)

    def vehicle_frames(self) -> List[dict]:
        return self.db.search_frames(category=CATEGORY_VEHICLE)

    def person_frames(self) -> List[dict]:
        return self.db.search_frames(category=CATEGORY_PERSON)

    def alert_ready_events(self) -> List[dict]:
        return self.db.get_events(alert_ready_only=True)

    def search_videos(self, query: Optional[str] = None, location: Optional[str] = None,
                      video_file: Optional[str] = None, start: Optional[datetime] = None,
                      end: Optional[datetime] = None, include_mock: bool = False,
                      limit: Optional[int] = None) -> List[dict]:
        """Search processed video frames (optionally including mock VLM test records)."""
        from src.config import SOURCE_VIDEO_MOCK, SOURCE_VIDEO_VLM

        if end is not None and start is not None and end < start:
            raise ValueError("end must not be before start")
        tokens = [t for t in tokenize(query) if t not in _STOPWORDS] if query else None
        sources = [SOURCE_VIDEO_VLM, SOURCE_VIDEO_MOCK] if include_mock else [SOURCE_VIDEO_VLM]
        return self.db.search_frames(
            tokens=tokens,
            location=location,
            start=start,
            end=end,
            limit=limit,
            source_types=sources,
            video_file=video_file,
        )
