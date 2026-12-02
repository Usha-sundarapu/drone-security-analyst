"""Session-scoped conversation context management for Stage 3."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from src.config import CATEGORY_PERSON, CATEGORY_VEHICLE
from src.models import parse_ts

_NEXT_PATTERNS = (
    r"\bwhat happened next\b",
    r"\bhappened after that\b",
    r"\bafter that\b",
    r"\bnext event\b",
    r"\bnext frame\b",
    r"\bwhat came next\b",
    r"\bsubsequently\b",
)
_PREV_PATTERNS = (
    r"\bwhat happened before that\b",
    r"\bbefore that\b",
    r"\bprevious event\b",
    r"\bprevious frame\b",
    r"\bearlier than that\b",
)
_PERSON_REFS = (
    r"\bthat person\b",
    r"\bthe same person\b",
    r"\bthis person\b",
    r"\bthat individual\b",
    r"\bthat worker\b",
    r"\bthat guard\b",
    r"\bthat driver\b",
    r"\b(him|her|them|they)\b",
)
_VEHICLE_REFS = (
    r"\bwhat vehicle\b",
    r"\bthat vehicle\b",
    r"\bthe same vehicle\b",
    r"\bthis vehicle\b",
    r"\bthat car\b",
    r"\bthe same car\b",
    r"\bthat truck\b",
    r"\bthe same truck\b",
    r"\bthat suv\b",
    r"\bthe same suv\b",
    r"\bthat van\b",
    r"\bthe same van\b",
)
_LOCATION_REFS = (
    r"\bthere\b",
    r"\bthat location\b",
    r"\bthe same location\b",
    r"\bthat zone\b",
    r"\bthe same zone\b",
    r"\bthat place\b",
    r"\bthe same place\b",
    
)
_FRAME_DETAIL_REFS = (
    r"\bthat frame\b",
    r"\bthis frame\b",
    r"\bthe same frame\b",
    r"\bmore details\b",
    r"\bdescribe (?:it|that|this)\b",
)
_TIME_REFS = (
    r"\bat that time\b",
    r"\baround then\b",
    r"\bthe same time\b",
    r"\bsame time\b",
)
_IT_REF = re.compile(r"\b(it|its|that sighting|that detection|that event)\b")


def _matches_any(text: str, patterns: Tuple[str, ...]) -> bool:
    return any(re.search(pat, text) for pat in patterns)


@dataclass(frozen=True)
class ConversationTurn:
    question: str
    answer: str
    tool_used: str
    matched_frame_ids: Tuple[str, ...]
    matched_objects: Tuple[str, ...]
    matched_locations: Tuple[str, ...]
    first_timestamp: Optional[str]
    last_timestamp: Optional[str]
    source_filter: Optional[str]
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ConversationSession:
    session_id: str
    turns: List[ConversationTurn] = field(default_factory=list)
    active_frame_ids: List[str] = field(default_factory=list)
    active_objects: List[str] = field(default_factory=list)
    last_person_object: Optional[str] = None
    last_vehicle_object: Optional[str] = None
    active_locations: List[str] = field(default_factory=list)
    first_timestamp: Optional[str] = None
    last_timestamp: Optional[str] = None
    active_source_filter: Optional[str] = None


@dataclass(frozen=True)
class ResolvedContext:
    is_follow_up: bool
    follow_up_kind: Optional[str] = None  # "next" | "previous" | "details" | "entity" | "location" | "time"
    resolved_frame_ids: Tuple[str, ...] = ()
    resolved_object_query: Optional[str] = None
    resolved_category: Optional[str] = None
    resolved_location: Optional[str] = None
    after_timestamp: Optional[datetime] = None
    before_timestamp: Optional[datetime] = None
    around_timestamp: Optional[datetime] = None
    inherited_source_filter: Optional[str] = None
    notes: Tuple[str, ...] = ()


class ContextManager:
    """Maintains isolated multi-turn context per conversation session."""

    def __init__(self, max_history: int = 20):
        self.max_history = max_history
        self._sessions: Dict[str, ConversationSession] = {}

    def get_or_create_session(self, session_id: str = "default") -> ConversationSession:
        sid = session_id or "default"
        if sid not in self._sessions:
            self._sessions[sid] = ConversationSession(session_id=sid)
        return self._sessions[sid]

    def has_session(self, session_id: str) -> bool:
        return session_id in self._sessions

    def clear_session(self, session_id: str = "default") -> None:
        self._sessions.pop(session_id or "default", None)

    def get_history(self, session_id: str = "default") -> List[ConversationTurn]:
        session = self._sessions.get(session_id or "default")
        return list(session.turns) if session else []

    def resolve_follow_up(self, session_id: str, question: str) -> ResolvedContext:
        """Resolve anaphoric and temporal references using ONLY the given session."""
        session = self._sessions.get(session_id or "default")
        if not session or not session.turns:
            return ResolvedContext(is_follow_up=False)

        low = question.lower().strip()
        notes: List[str] = []
        follow_up_kind: Optional[str] = None
        resolved_frame_ids: Tuple[str, ...] = ()
        resolved_object_query: Optional[str] = None
        resolved_category: Optional[str] = None
        resolved_location: Optional[str] = None
        after_ts: Optional[datetime] = None
        before_ts: Optional[datetime] = None
        around_ts: Optional[datetime] = None

        if _matches_any(low, _NEXT_PATTERNS) and session.last_timestamp:
            follow_up_kind = "next"
            after_ts = parse_ts(session.last_timestamp)
            notes.append(f"after {session.last_timestamp}")

        elif _matches_any(low, _PREV_PATTERNS) and session.first_timestamp:
            follow_up_kind = "previous"
            before_ts = parse_ts(session.first_timestamp)
            notes.append(f"before {session.first_timestamp}")

        if _matches_any(low, _PERSON_REFS):
            follow_up_kind = follow_up_kind or "entity"
            resolved_category = CATEGORY_PERSON
            if session.active_frame_ids:
                resolved_frame_ids = tuple(session.active_frame_ids)
            if session.last_person_object:
                resolved_object_query = session.last_person_object
                notes.append(f"person='{session.last_person_object}'")
            elif session.active_frame_ids:
                notes.append("referencing person from prior turn")

        elif _matches_any(low, _VEHICLE_REFS):
            follow_up_kind = follow_up_kind or "entity"
            resolved_category = CATEGORY_VEHICLE
            if session.active_frame_ids:
                resolved_frame_ids = tuple(session.active_frame_ids)
            if session.last_vehicle_object:
                resolved_object_query = session.last_vehicle_object
                notes.append(f"vehicle='{session.last_vehicle_object}'")
            elif session.active_frame_ids:
                notes.append("referencing vehicle from prior turn")

        elif _matches_any(low, _FRAME_DETAIL_REFS) and session.active_frame_ids:
            follow_up_kind = follow_up_kind or "details"
            resolved_frame_ids = tuple(session.active_frame_ids)
            notes.append(f"frames={','.join(resolved_frame_ids)}")

        elif _IT_REF.search(low):
            if session.active_frame_ids:
                follow_up_kind = follow_up_kind or "details"
                resolved_frame_ids = tuple(session.active_frame_ids)
                if session.active_objects:
                    resolved_object_query = session.active_objects[0]
                notes.append("referencing prior sighting")

        if _matches_any(low, _LOCATION_REFS) and session.active_locations:
            follow_up_kind = follow_up_kind or "location"
            resolved_location = session.active_locations[-1]
            notes.append(f"location='{resolved_location}'")

        if _matches_any(low, _TIME_REFS) and session.last_timestamp:
            follow_up_kind = follow_up_kind or "time"
            around_ts = parse_ts(session.last_timestamp)
            notes.append(f"time={session.last_timestamp}")

        # Telemetry follow-up without an explicit location/frame in question
        if not follow_up_kind and any(
            w in low for w in ("telemetry", "altitude", "latitude", "longitude", "coordinates", "speed")
        ) and session.active_frame_ids:
            follow_up_kind = "details"
            resolved_frame_ids = tuple(session.active_frame_ids)
            notes.append("telemetry for prior frames")

        is_follow_up = follow_up_kind is not None
        return ResolvedContext(
            is_follow_up=is_follow_up,
            follow_up_kind=follow_up_kind,
            resolved_frame_ids=resolved_frame_ids,
            resolved_object_query=resolved_object_query,
            resolved_category=resolved_category,
            resolved_location=resolved_location,
            after_timestamp=after_ts,
            before_timestamp=before_ts,
            around_timestamp=around_ts,
            inherited_source_filter=session.active_source_filter if is_follow_up else None,
            notes=tuple(notes),
        )

    def record_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        tool_used: str,
        frames: List[dict],
        source_filter: Optional[str] = None,
        is_follow_up: bool = False,
    ) -> ConversationTurn:
        """Persist turn history and update active context entities for future follow-ups."""
        session = self.get_or_create_session(session_id)

        frame_ids = tuple(f["frame_id"] for f in frames if f.get("frame_id"))
        locations: List[str] = []
        all_objects: List[str] = []
        last_person: Optional[str] = None
        last_vehicle: Optional[str] = None
        timestamps = sorted(f["timestamp"] for f in frames if f.get("timestamp"))

        for f in frames:
            loc = f.get("location")
            if loc and loc not in locations:
                locations.append(loc)
            for obj in f.get("objects", []):
                name = obj.get("name")
                cat = obj.get("category")
                if name and name not in all_objects:
                    all_objects.append(name)
                if cat == CATEGORY_PERSON and name:
                    last_person = name
                elif cat == CATEGORY_VEHICLE and name:
                    last_vehicle = name

        first_ts = timestamps[0] if timestamps else None
        last_ts = timestamps[-1] if timestamps else None

        turn = ConversationTurn(
            question=question,
            answer=answer,
            tool_used=tool_used,
            matched_frame_ids=frame_ids,
            matched_objects=tuple(all_objects),
            matched_locations=tuple(locations),
            first_timestamp=first_ts,
            last_timestamp=last_ts,
            source_filter=source_filter,
        )
        session.turns.append(turn)
        if len(session.turns) > self.max_history:
            session.turns = session.turns[-self.max_history:]

        if frames:
            session.active_frame_ids = list(frame_ids)
            session.active_objects = all_objects
            if last_person:
                session.last_person_object = last_person
            elif not is_follow_up:
                session.last_person_object = None
            if last_vehicle:
                session.last_vehicle_object = last_vehicle
            elif not is_follow_up:
                session.last_vehicle_object = None
            session.active_locations = locations
            session.first_timestamp = first_ts
            session.last_timestamp = last_ts
            session.active_source_filter = source_filter
        elif not is_follow_up:
            # New unrelated query with zero matches resets stale active focus
            session.active_frame_ids = []
            session.active_objects = []
            session.last_person_object = None
            session.last_vehicle_object = None
            session.active_locations = []
            session.first_timestamp = None
            session.last_timestamp = None
            session.active_source_filter = source_filter

        return turn
