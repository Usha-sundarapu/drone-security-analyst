"""Agent tool wrappers over Stage 1 & Stage 2 indexing and SQLite storage."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Optional

from src.config import (
    CATEGORY_PERSON,
    CATEGORY_VEHICLE,
    SOURCE_SIMULATED,
    SOURCE_VIDEO_MOCK,
    SOURCE_VIDEO_VLM,
    ZONES,
)
from src.database import tokenize
from src.frame_indexer import FrameIndexer, _STOPWORDS, resolve_time_of_day, sample_midnight


def _clean_tokens(query: Optional[str]) -> Optional[List[str]]:
    if not query:
        return None
    tokens = [t for t in tokenize(query) if t not in _STOPWORDS]
    return tokens or None


def source_label(source_type: str) -> str:
    """Human-readable label clearly separating actual video, simulated, and mock records."""
    if source_type == SOURCE_VIDEO_VLM:
        return "actual video analysis (video_vlm)"
    if source_type == SOURCE_VIDEO_MOCK:
        return "mock VLM test output (video_vlm_mock)"
    if source_type == SOURCE_SIMULATED:
        return "simulated sample record (simulated)"
    return source_type


class AgentToolset:
    """Database-grounded tools invoked by SecurityAnalystAgent."""

    def __init__(self, indexer: FrameIndexer):
        self.indexer = indexer
        self.db = indexer.db

    def list_known_locations(self) -> List[str]:
        """Return distinct locations in SQLite merged with known Stage 1 patrol zones."""
        seen = {}
        for loc in list(ZONES) + self.db.get_locations():
            if loc and loc.lower() not in seen:
                seen[loc.lower()] = loc
        return list(seen.values())

    def search_objects(
        self,
        query: str,
        location: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        source_types: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
    ) -> List[dict]:
        """Search frames matching object names, descriptions, locations, or linked events."""
        tokens = _clean_tokens(query)
        if not tokens and not location and not start and not end:
            return []
        results = self.db.search_frames(
            tokens=tokens,
            location=location,
            start=start,
            end=end,
            source_types=source_types,
            limit=limit,
        )
        if not results and tokens:
            results = self._search_frames_via_events(
                tokens=tokens,
                location=location,
                start=start,
                end=end,
                source_types=source_types,
                limit=limit,
            )
        return results

    def _search_frames_via_events(
        self,
        tokens: List[str],
        location: Optional[str] = None,
        category: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        source_types: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
    ) -> List[dict]:
        events = self.db.get_events(location=location)
        matched_fids: List[str] = []
        for ev in events:
            haystack = f"{ev['event_type']} {ev['description']} {ev['location']}".lower()
            if all(tok.lower() in haystack for tok in tokens):
                matched_fids.append(ev["frame_id"])
        if not matched_fids:
            return []
        allowed_sources = set(source_types) if source_types is not None else None
        frames: List[dict] = []
        for fid in dict.fromkeys(matched_fids):
            frame = self.db.get_frame_by_id(fid)
            if not frame:
                continue
            if allowed_sources is not None and frame["source_type"] not in allowed_sources:
                continue
            if category and not any(o["category"] == category for o in frame["objects"]):
                continue
            if start and frame["timestamp"] < start.strftime("%Y-%m-%dT%H:%M:%S"):
                continue
            if end and frame["timestamp"] > end.strftime("%Y-%m-%dT%H:%M:%S"):
                continue
            frames.append(frame)
            if limit and len(frames) >= limit:
                break
        return frames

    def search_people(
        self,
        query: Optional[str] = None,
        location: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        source_types: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
    ) -> List[dict]:
        """Search frames with detected people (optionally filtered by text, location, or time)."""
        return self.db.search_frames(
            tokens=_clean_tokens(query),
            location=location,
            category=CATEGORY_PERSON,
            start=start,
            end=end,
            source_types=source_types,
            limit=limit,
        )

    def search_vehicles(
        self,
        query: Optional[str] = None,
        location: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        source_types: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
    ) -> List[dict]:
        """Search frames with detected vehicles (optionally filtered by text, location, or time)."""
        return self.db.search_frames(
            tokens=_clean_tokens(query),
            location=location,
            category=CATEGORY_VEHICLE,
            start=start,
            end=end,
            source_types=source_types,
            limit=limit,
        )

    def search_by_time(
        self,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        at_time: Optional[str] = None,
        around: Optional[datetime] = None,
        around_midnight: bool = False,
        minutes: int = 30,
        location: Optional[str] = None,
        category: Optional[str] = None,
        query: Optional[str] = None,
        source_types: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
    ) -> List[dict]:
        """Search frames by explicit time range, HH:MM on sample timeline, or midnight window."""
        if around_midnight:
            center = sample_midnight()
            start = center - timedelta(minutes=minutes)
            end = center + timedelta(minutes=minutes)
        elif at_time is not None:
            center = resolve_time_of_day(at_time)
            start = center - timedelta(minutes=minutes)
            end = center + timedelta(minutes=minutes)
        elif around is not None:
            start = around - timedelta(minutes=minutes)
            end = around + timedelta(minutes=minutes)
        elif start is not None and end is None:
            end = start + timedelta(minutes=minutes)
        elif end is not None and start is None:
            start = end - timedelta(minutes=minutes)

        if start is not None and end is not None and end < start:
            raise ValueError("end must not be before start")

        return self.db.search_frames(
            tokens=_clean_tokens(query),
            location=location,
            category=category,
            start=start,
            end=end,
            source_types=source_types,
            limit=limit,
        )

    def search_by_location(
        self,
        location: str,
        query: Optional[str] = None,
        category: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        source_types: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
    ) -> List[dict]:
        """Search all frames recorded at a location/zone."""
        return self.db.search_frames(
            tokens=_clean_tokens(query),
            location=location,
            category=category,
            start=start,
            end=end,
            source_types=source_types,
            limit=limit,
        )

    def get_frame_descriptions(
        self,
        frame_id: Optional[str] = None,
        frame_ids: Optional[Iterable[str]] = None,
        query: Optional[str] = None,
        source_types: Optional[Iterable[str]] = None,
        limit: int = 10,
    ) -> List[dict]:
        """Retrieve stored frame descriptions by frame ID(s) or text query."""
        if frame_id:
            row = self.db.get_frame_by_id(frame_id)
            return [row] if row else []
        if frame_ids is not None:
            results = []
            for fid in frame_ids:
                row = self.db.get_frame_by_id(fid)
                if row:
                    results.append(row)
            return results
        return self.db.search_frames(
            tokens=_clean_tokens(query),
            source_types=source_types,
            limit=limit,
        )

    def get_video_analysis_results(
        self,
        query: Optional[str] = None,
        location: Optional[str] = None,
        video_file: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        include_mock: bool = False,
        limit: Optional[int] = None,
    ) -> List[dict]:
        """Retrieve Stage 2 processed video frame analysis results (excluding mock by default)."""
        return self.indexer.search_videos(
            query=query,
            location=location,
            video_file=video_file,
            start=start,
            end=end,
            include_mock=include_mock,
            limit=limit,
        )

    def get_telemetry(
        self,
        zone: Optional[str] = None,
        frame_id: Optional[str] = None,
        frame_ids: Optional[Iterable[str]] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> List[dict]:
        """Retrieve stored drone telemetry associated with frame(s) or zone/time window.

        Never invents telemetry for video frames where telemetry_id is NULL.
        """
        target_ids = list(frame_ids) if frame_ids is not None else ([frame_id] if frame_id else [])
        if target_ids:
            telemetry_rows: List[dict] = []
            for fid in target_ids:
                frame = self.db.get_frame_by_id(fid)
                if frame and frame.get("telemetry_id"):
                    telemetry_rows.append(
                        {
                            "telemetry_id": frame["telemetry_id"],
                            "frame_id": frame["frame_id"],
                            "timestamp": frame["timestamp"],
                            "drone_id": frame["drone_id"],
                            "zone": frame["location"],
                            "latitude": frame["latitude"],
                            "longitude": frame["longitude"],
                            "altitude_m": frame["altitude_m"],
                            "speed_mps": frame["speed_mps"],
                            "source_type": frame["source_type"],
                        }
                    )
            return telemetry_rows
        return self.db.get_telemetry(zone=zone, limit=limit, start=start, end=end)

    def get_next_frames(
        self,
        after_timestamp: datetime,
        location: Optional[str] = None,
        category: Optional[str] = None,
        source_types: Optional[Iterable[str]] = None,
        limit: int = 5,
    ) -> List[dict]:
        """Retrieve chronological frames strictly after `after_timestamp`."""
        return self.db.search_frames(
            location=location,
            category=category,
            start=after_timestamp + timedelta(seconds=1),
            source_types=source_types,
            limit=limit,
        )

    def get_previous_frames(
        self,
        before_timestamp: datetime,
        location: Optional[str] = None,
        category: Optional[str] = None,
        source_types: Optional[Iterable[str]] = None,
        limit: int = 5,
    ) -> List[dict]:
        """Retrieve frames strictly before `before_timestamp` (most recent first, returned ascending)."""
        rows = self.db.search_frames(
            location=location,
            category=category,
            end=before_timestamp - timedelta(seconds=1),
            source_types=source_types,
        )
        return rows[-limit:] if limit and len(rows) > limit else rows

    @staticmethod
    def tool_descriptions() -> Dict[str, str]:
        return {
            "search_objects": "Search frames by object name or scene description keywords.",
            "search_people": "Search frames containing detected persons.",
            "search_vehicles": "Search frames containing detected vehicles.",
            "search_by_time": "Search frames by time range, time of day, or midnight window.",
            "search_by_location": "Search frames recorded at a specific location or zone.",
            "get_frame_descriptions": "Retrieve stored descriptions by frame ID or keywords.",
            "get_video_analysis_results": "Retrieve Stage 2 processed video VLM results.",
            "get_telemetry": "Retrieve stored drone telemetry for frames, zones, or time ranges.",
            "get_next_frames": "Retrieve frames occurring after a given timestamp.",
        }
