"""Stage 3 conversational Drone Security Analyst Agent.

Follows a deterministic, database-grounded workflow first:
- Converts natural-language security questions into structured SQLite queries via AgentToolset.
- Maintains isolated multi-turn conversation context via ContextManager.
- Optionally uses a local Ollama text LLM only when enabled and available; never requires
  paid APIs, never auto-downloads models, and never fabricates detections or confidence scores.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.agent_tools import AgentToolset, source_label
from src.config import (
    CATEGORY_PERSON,
    CATEGORY_VEHICLE,
    DEFAULT_LLM_MODEL,
    OLLAMA_BASE_URL,
    SOURCE_SIMULATED,
    SOURCE_VIDEO_MOCK,
    SOURCE_VIDEO_VLM,
)
from src.context_manager import ContextManager, ResolvedContext
from src.frame_indexer import FrameIndexer, resolve_time_of_day, sample_midnight

# Conversational filler stripped before keyword search so natural questions match indexed tokens.
_NL_FILLER = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "did", "does", "has", "have", "had", "can", "could", "would", "should",
    "what", "when", "where", "who", "which", "how", "why",
    "show", "find", "list", "get", "tell", "give", "check", "search", "look",
    "me", "us", "about", "all", "any", "some", "there", "here",
    "in", "on", "at", "by", "near", "around", "from", "to", "for", "of", "with", "during",
    "seen", "spotted", "detected", "observed", "recorded", "logged", "happened", "occurred",
    "frame", "frames", "event", "events", "activity", "sighting", "sightings",
    "record", "records", "data", "details", "info", "information", "please",
    "real", "actual", "video", "videos", "simulated", "simulation", "sample", "mock",
    "doing", "else", "more", "same", "that", "this", "these", "those", "it", "its", "other", "details", "that", "this", "same", "about",
}

_GENERIC_VEHICLE_WORDS = {"vehicle", "vehicles", "car", "cars", "auto", "automobile"}
_GENERIC_PERSON_WORDS = {"person", "persons", "people", "anyone", "someone", "somebody", "human", "humans"}

_FRAME_ID_RE = re.compile(r"\b(FRM-\d+|VID-[A-Za-z0-9_-]+)\b", re.IGNORECASE)
_FULL_DT_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?)\b")
_DATE_ONLY_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_HHMM_RE = re.compile(r"\b(\d{1,2}:\d{2})(?:\s*(am|pm))?\b", re.IGNORECASE)


def _parse_dt_str(text: str) -> datetime:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unsupported datetime format: {text}")


def _to_24h_hhmm(raw: str, ampm: Optional[str]) -> Optional[str]:
    try:
        hour_s, min_s = raw.split(":")
        hour, minute = int(hour_s), int(min_s)
    except ValueError:
        return None
    if minute < 0 or minute > 59:
        return None
    if ampm:
        ap = ampm.lower()
        if hour < 1 or hour > 12:
            return None
        if ap == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
    elif hour < 0 or hour > 23:
        return None
    return f"{hour:02d}:{minute:02d}"


class BaseLLMClient:
    """Optional LLM phrasing interface; deterministic mode does not require it."""

    model_name: str = ""

    def is_available(self) -> Tuple[bool, str]:
        return False, "No LLM configured."

    def summarize(self, question: str, grounded_facts: str) -> str:
        raise NotImplementedError


class OllamaLLMClient(BaseLLMClient):
    """Lightweight local Ollama text client (zero external dependencies)."""

    def __init__(
        self,
        model_name: str = DEFAULT_LLM_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        timeout_seconds: float = 30.0,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _http_json(self, path: str, payload: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
        with urllib.request.urlopen(req, timeout=timeout or self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def is_available(self) -> Tuple[bool, str]:
        try:
            data = self._http_json("/api/tags", timeout=2.0)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            return False, f"Ollama unavailable at {self.base_url} ({exc})"

        models = [str(m.get("name", "")) for m in data.get("models", []) if isinstance(m, dict)]
        target = self.model_name.lower()
        for m in models:
            ml = m.lower()
            if ml == target or ml == f"{target}:latest" or (":" not in target and ml.split(":", 1)[0] == target):
                return True, f"Ollama LLM ready (model: {m})"
        return False, f"Ollama running, but model '{self.model_name}' is not installed (run: ollama pull {self.model_name})"

    def summarize(self, question: str, grounded_facts: str) -> str:
        prompt = (
            "You are a factual Drone Security Analyst assistant. Answer the user's question in 1-3 concise sentences "
            "using ONLY the database records below. Always preserve exact frame IDs, timestamps, and source labels "
            "(actual video analysis vs simulated vs mock). Never invent objects, events, telemetry, or confidence scores.\n\n"
            f"Question: {question}\n\nDatabase records:\n{grounded_facts}"
        )
        resp = self._http_json(
            "/api/chat",
            payload={
                "model": self.model_name,
                "stream": False,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        msg = resp.get("message") if isinstance(resp, dict) else None
        if isinstance(msg, dict) and msg.get("content"):
            return str(msg["content"]).strip()
        if isinstance(resp, dict) and resp.get("response"):
            return str(resp["response"]).strip()
        raise ValueError("Ollama returned an empty response")


@dataclass(frozen=True)
class AgentResponse:
    question: str
    answer: str
    tool_used: str
    session_id: str
    records: Tuple[dict, ...] = ()
    telemetry: Tuple[dict, ...] = ()
    source_filter: Optional[str] = None
    is_follow_up: bool = False
    llm_used: bool = False
    llm_status: str = "Deterministic mode (LLM not used)"
    context_notes: Tuple[str, ...] = ()


class SecurityAnalystAgent:
    """Conversational security analyst grounded in SQLite frame, object, and telemetry records."""

    def __init__(
        self,
        indexer: FrameIndexer,
        context_manager: Optional[ContextManager] = None,
        llm_client: Optional[BaseLLMClient] = None,
        use_llm: bool = False,
    ):
        self.indexer = indexer
        self.tools = AgentToolset(indexer)
        self.context = context_manager or ContextManager()
        self.llm_client = llm_client
        self.use_llm = use_llm

    def ask(
        self,
        question: str,
        session_id: str = "default",
        source_scope: Optional[str] = None,
    ) -> AgentResponse:
        """Answer a natural-language security question using database tools and session context."""
        cleaned = (question or "").strip()
        if not cleaned:
            return AgentResponse(
                question=question,
                answer="Please provide a security question to search the database.",
                tool_used="none",
                session_id=session_id,
            )

        resolved = self.context.resolve_follow_up(session_id, cleaned)
        low = cleaned.lower()

        # 1. Source scope filter (explicit argument -> question phrasing -> inherited follow-up scope)
        source_types, scope_name = self._detect_source_scope(low, source_scope, resolved.inherited_source_filter)

        # 2. Extract location, time window, frame IDs, category, and object tokens
        frame_ids = _FRAME_ID_RE.findall(cleaned)
        location = self._detect_location(low) or resolved.resolved_location
        time_spec = self._detect_time_spec(cleaned, low, resolved)
        is_telemetry_q = self._is_telemetry_query(low)
        is_video_q = self._is_video_query(low)
        category, object_query = self._detect_category_and_query(cleaned, low, location, resolved)

        # 3. Route deterministically to AgentToolset
        tool_used, frames, telemetry_rows = self._execute_tools(
            low=low,
            resolved=resolved,
            frame_ids=frame_ids,
            location=location,
            time_spec=time_spec,
            source_types=source_types,
            scope_name=scope_name,
            is_telemetry_q=is_telemetry_q,
            is_video_q=is_video_q,
            category=category,
            object_query=object_query,
        )

        # 4. Build grounded deterministic answer
        deterministic_answer = self._format_answer(
            question=cleaned,
            tool_used=tool_used,
            frames=frames,
            telemetry_rows=telemetry_rows,
            scope_name=scope_name,
            location=location,
            time_spec=time_spec,
            resolved=resolved,
        )

        # 5. Optional LLM enhancement (never fails or invents facts if unavailable)
        final_answer, llm_used, llm_status = self._maybe_enhance_with_llm(
            cleaned, deterministic_answer, frames, telemetry_rows
        )

        # 6. Record turn in session context
        self.context.record_turn(
            session_id=session_id,
            question=cleaned,
            answer=final_answer,
            tool_used=tool_used,
            frames=frames,
            source_filter=scope_name,
            is_follow_up=resolved.is_follow_up,
        )

        return AgentResponse(
            question=cleaned,
            answer=final_answer,
            tool_used=tool_used,
            session_id=session_id,
            records=tuple(frames),
            telemetry=tuple(telemetry_rows),
            source_filter=scope_name,
            is_follow_up=resolved.is_follow_up,
            llm_used=llm_used,
            llm_status=llm_status,
            context_notes=resolved.notes,
        )

    # ---- parsing helpers ----
    @staticmethod
    def _detect_source_scope(
        low: str, explicit_scope: Optional[str], inherited: Optional[str]
    ) -> Tuple[Optional[List[str]], Optional[str]]:
        if explicit_scope == "video":
            return [SOURCE_VIDEO_VLM], "video"
        if explicit_scope == "simulated":
            return [SOURCE_SIMULATED], "simulated"
        if explicit_scope == "mock":
            return [SOURCE_VIDEO_MOCK], "mock"
        if explicit_scope == "all":
            return None, None

        if any(p in low for p in ("mock video", "mock vlm", "mock data", "mock test")):
            return [SOURCE_VIDEO_MOCK], "mock"
        if any(p in low for p in (
            "actual video", "real video", "video analysis", "video frame", "video frames",
            "processed video", "from video", "from the video", "recorded video",
        )):
            return [SOURCE_VIDEO_VLM], "video"
        if any(p in low for p in ("simulated", "simulation", "sample data", "sample dataset")):
            return [SOURCE_SIMULATED], "simulated"
        if inherited == "video":
            return [SOURCE_VIDEO_VLM], "video"
        if inherited == "simulated":
            return [SOURCE_SIMULATED], "simulated"
        if inherited == "mock":
            return [SOURCE_VIDEO_MOCK], "mock"
        return None, None

    def _detect_location(self, low: str) -> Optional[str]:
        known = sorted(self.tools.list_known_locations(), key=len, reverse=True)
        for loc in known:
            if re.search(rf"\b{re.escape(loc.lower())}\b", low):
                return loc
        # Common shorthand aliases only when exact DB location didn't match
        if "parking" in low:
            return "Parking Area"
        if "boundary" in low or "perimeter" in low:
            return "Property Boundary"
        return None

    @staticmethod
    def _detect_time_spec(cleaned: str, low: str, resolved: ResolvedContext) -> Dict[str, Any]:
        spec: Dict[str, Any] = {}

        # Explicit full datetimes: YYYY-MM-DD HH:MM[:SS]
        full_dts = _FULL_DT_RE.findall(cleaned)
        if len(full_dts) >= 2:
            dt1, dt2 = _parse_dt_str(full_dts[0]), _parse_dt_str(full_dts[1])
            spec["start"], spec["end"] = (dt1, dt2) if dt1 <= dt2 else (dt2, dt1)
            return spec
        if len(full_dts) == 1:
            center = _parse_dt_str(full_dts[0])
            spec["around"] = center
            spec["minutes"] = 10 if re.search(r"\bat\s+" + re.escape(full_dts[0]), cleaned) else 30
            return spec

        # Date-only filter: YYYY-MM-DD
        dates = _DATE_ONLY_RE.findall(cleaned)
        if len(dates) >= 2:
            d1 = datetime.strptime(dates[0], "%Y-%m-%d")
            d2 = datetime.strptime(dates[1], "%Y-%m-%d") + timedelta(hours=23, minutes=59, seconds=59)
            spec["start"], spec["end"] = (d1, d2) if d1 <= d2 else (d2, d1)
            return spec
        if len(dates) == 1:
            d = datetime.strptime(dates[0], "%Y-%m-%d")
            spec["start"] = d
            spec["end"] = d + timedelta(hours=23, minutes=59, seconds=59)
            return spec

        # Midnight phrases
        if "after midnight" in low:
            mid = sample_midnight()
            spec["start"] = mid
            spec["end"] = mid + timedelta(hours=6)
            return spec
        if "before midnight" in low:
            mid = sample_midnight()
            spec["start"] = mid - timedelta(hours=6)
            spec["end"] = mid
            return spec
        if "midnight" in low:
            spec["around_midnight"] = True
            spec["minutes"] = 30
            return spec

        # Time-of-day HH:MM (supports ranges like "between 23:30 and 00:30")
        hhmm_matches = _HHMM_RE.findall(cleaned)
        times_24 = [t for t in (_to_24h_hhmm(raw, ap) for raw, ap in hhmm_matches) if t]
        if len(times_24) >= 2:
            dt1 = resolve_time_of_day(times_24[0])
            dt2 = resolve_time_of_day(times_24[1])
            spec["start"], spec["end"] = (dt1, dt2) if dt1 <= dt2 else (dt2, dt1)
            return spec
        if len(times_24) == 1:
            spec["at_time"] = times_24[0]
            spec["minutes"] = 30 if "around" in low else 10
            return spec

        if resolved.around_timestamp is not None:
            spec["around"] = resolved.around_timestamp
            spec["minutes"] = 10
        return spec

    @staticmethod
    def _is_telemetry_query(low: str) -> bool:
        if re.search(r"\b(telemetry|altitude|latitude|longitude|coordinates|speed|gps)\b", low):
            return True
        return bool(
            re.search(r"\bwhere was the drone\b|\bdrone position\b|\bdrone status\b|\bdrone flight\b", low)
        )

    @staticmethod
    def _is_video_query(low: str) -> bool:
        return any(
            p in low
            for p in (
                "video analysis", "video result", "video results", "processed video",
                "actual video", "real video", "video frame", "video frames", "from the video",
            )
        )

    def _detect_category_and_query(
        self, cleaned: str, low: str, location: Optional[str], resolved: ResolvedContext
    ) -> Tuple[Optional[str], Optional[str]]:
        category: Optional[str] = None
        if any(re.search(rf"\b{w}\b", low) for w in _GENERIC_VEHICLE_WORDS | {"truck", "suv", "van", "sedan", "pickup", "forklift"}):
            category = CATEGORY_VEHICLE
        elif any(re.search(rf"\b{w}\b", low) for w in _GENERIC_PERSON_WORDS | {"worker", "guard", "driver", "pedestrian", "loitering"}):
            category = CATEGORY_PERSON

        # Strip timestamps, dates, frame IDs, and location words before extracting object tokens
        scrubbed = _FULL_DT_RE.sub(" ", cleaned)
        scrubbed = _DATE_ONLY_RE.sub(" ", scrubbed)
        scrubbed = _HHMM_RE.sub(" ", scrubbed)
        scrubbed = _FRAME_ID_RE.sub(" ", scrubbed)
        if location:
            scrubbed = re.sub(re.escape(location), " ", scrubbed, flags=re.IGNORECASE)

        raw_tokens = re.findall(r"\w+", scrubbed.lower())
        drop = set(_NL_FILLER) | {"midnight", "after", "before", "between", "and", "am", "pm", "telemetry", "drone"}
        if location:
            drop.update(re.findall(r"\w+", location.lower()))
        meaningful = [t for t in raw_tokens if t not in drop]

        # Strip generic category words when category filter is already active
        if category == CATEGORY_VEHICLE:
            meaningful = [t for t in meaningful if t not in _GENERIC_VEHICLE_WORDS]
        elif category == CATEGORY_PERSON:
            meaningful = [t for t in meaningful if t not in _GENERIC_PERSON_WORDS]

        query_str = " ".join(meaningful) if meaningful else None

        if resolved.is_follow_up and resolved.resolved_object_query:
            query_str = resolved.resolved_object_query

        if resolved.is_follow_up and resolved.resolved_category:
            category = resolved.resolved_category

        return category, query_str

    # ---- tool routing ----
    def _execute_tools(
        self,
        low: str,
        resolved: ResolvedContext,
        frame_ids: List[str],
        location: Optional[str],
        time_spec: Dict[str, Any],
        source_types: Optional[Iterable[str]],
        scope_name: Optional[str],
        is_telemetry_q: bool,
        is_video_q: bool,
        category: Optional[str],
        object_query: Optional[str],
    ) -> Tuple[str, List[dict], List[dict]]:
        # 1. Explicit frame ID lookup
        if frame_ids:
            frames = self.tools.get_frame_descriptions(frame_ids=frame_ids)
            telemetry_rows = self.tools.get_telemetry(frame_ids=frame_ids) if is_telemetry_q else []
            return "get_frame_descriptions", frames, telemetry_rows

        # 2. Temporal follow-ups ("what happened next" / "before that")
        if resolved.follow_up_kind == "next" and resolved.after_timestamp is not None:
            frames = self.tools.get_next_frames(
                after_timestamp=resolved.after_timestamp,
                location=location if location != resolved.resolved_location or "there" in low else None,
                category=category,
                source_types=source_types,
            )
            return "get_next_frames", frames, []

        if resolved.follow_up_kind == "previous" and resolved.before_timestamp is not None:
            frames = self.tools.get_previous_frames(
                before_timestamp=resolved.before_timestamp,
                location=location if location != resolved.resolved_location or "there" in low else None,
                category=category,
                source_types=source_types,
            )
            return "get_previous_frames", frames, []

        # 3. Telemetry query
        if is_telemetry_q:
            if resolved.resolved_frame_ids and not time_spec:
                frames = self.tools.get_frame_descriptions(frame_ids=resolved.resolved_frame_ids)
                telemetry_rows = self.tools.get_telemetry(frame_ids=resolved.resolved_frame_ids)
                return "get_telemetry", frames, telemetry_rows
            telemetry_rows = self.tools.get_telemetry(
                zone=location,
                start=time_spec.get("start"),
                end=time_spec.get("end"),
                limit=10,
            )
            frames = self.tools.search_by_time(
                start=time_spec.get("start"),
                end=time_spec.get("end"),
                at_time=time_spec.get("at_time"),
                around=time_spec.get("around"),
                around_midnight=time_spec.get("around_midnight", False),
                minutes=time_spec.get("minutes", 30),
                location=location,
                source_types=source_types,
                limit=10,
            ) if (location or time_spec) else []
            return "get_telemetry", frames, telemetry_rows

        # 4. Follow-up referring directly to prior frame(s) (e.g. "what was that person doing?", "describe it")
        if resolved.is_follow_up and resolved.resolved_frame_ids and not time_spec:
            # If user introduced a new explicit location that differs from prior turn, search across DB instead
            new_location_introduced = location is not None and location != resolved.resolved_location
            if not new_location_introduced and not any(w in low for w in ("anywhere else", "other", "all ")):
                frames = self.tools.get_frame_descriptions(frame_ids=resolved.resolved_frame_ids)
                return "get_frame_descriptions", frames, []

        # 5. Stage 2 video-analysis query
        if is_video_q and not time_spec and not category:
            frames = self.tools.get_video_analysis_results(
                query=object_query,
                location=location,
                include_mock=(scope_name == "mock"),
            )
            return "get_video_analysis_results", frames, []

        # 6. Time-based query (with optional location/category/object filters)
        if time_spec:
            frames = self.tools.search_by_time(
                start=time_spec.get("start"),
                end=time_spec.get("end"),
                at_time=time_spec.get("at_time"),
                around=time_spec.get("around"),
                around_midnight=time_spec.get("around_midnight", False),
                minutes=time_spec.get("minutes", 30),
                location=location,
                category=category,
                query=object_query,
                source_types=source_types,
            )
            return "search_by_time", frames, []

        # 7. Category queries (people / vehicles)
        if category == CATEGORY_VEHICLE:
            frames = self.tools.search_vehicles(
                query=object_query,
                location=location,
                source_types=source_types,
            )
            if not frames and object_query:
                # Fallback in case vehicle model/color wasn't tagged with category='vehicle'
                frames = self.tools.search_objects(
                    query=object_query, location=location, source_types=source_types
                )
            return "search_vehicles", frames, []

        if category == CATEGORY_PERSON:
            frames = self.tools.search_people(
                query=object_query,
                location=location,
                source_types=source_types,
            )
            if not frames and object_query:
                frames = self.tools.search_objects(
                    query=object_query, location=location, source_types=source_types
                )
            return "search_people", frames, []

        # 8. Location-only query
        if location and not object_query:
            frames = self.tools.search_by_location(location=location, source_types=source_types)
            return "search_by_location", frames, []

        # 9. General object / description search
        if object_query:
            frames = self.tools.search_objects(
                query=object_query,
                location=location,
                source_types=source_types,
            )
            return "search_objects", frames, []

        # 10. Unrecognized or overly broad query without matching filters
        return "search_objects", [], []

    # ---- response formatting ----
    @staticmethod
    def _format_frame_line(f: dict) -> str:
        ts = f["timestamp"].replace("T", " ")
        objs = []
        for o in f.get("objects", []):
            if o.get("confidence") is not None:
                objs.append(f"{o['name']} [{o['category']}, conf={o['confidence']:.2f}]")
            else:
                objs.append(f"{o['name']} [{o['category']}]")
        obj_str = ", ".join(objs) if objs else "none recorded"
        if f.get("telemetry_id"):
            tel_str = (
                f"{f['drone_id']} (lat={f['latitude']}, lon={f['longitude']}, "
                f"alt={f['altitude_m']}m, speed={f['speed_mps']}m/s)"
            )
        else:
            tel_str = "none recorded"
        extra = f" | Video: {f['video_file']}" if f.get("video_file") else ""
        return (
            f"- [{f['frame_id']}] {ts} | {f['location']} | Source: {source_label(f['source_type'])}{extra}\n"
            f"  Description: {f['description']}\n"
            f"  Objects: {obj_str} | Telemetry: {tel_str}"
        )

    def _format_answer(
        self,
        question: str,
        tool_used: str,
        frames: List[dict],
        telemetry_rows: List[dict],
        scope_name: Optional[str],
        location: Optional[str],
        time_spec: Dict[str, Any],
        resolved: ResolvedContext,
    ) -> str:
        header_notes: List[str] = []
        if resolved.is_follow_up and resolved.notes:
            header_notes.append(f"Context resolved: {', '.join(resolved.notes)}")
        if scope_name:
            header_notes.append(f"Source filter: {scope_name}")

        if tool_used == "get_telemetry":
            lines = []
            if header_notes:
                lines.append(" | ".join(header_notes))
            if telemetry_rows:
                lines.append(f"Found {len(telemetry_rows)} stored telemetry record(s):")
                for t in telemetry_rows:
                    fid_part = f"frame={t['frame_id']} | " if t.get("frame_id") else ""
                    lines.append(
                        f"- [{t['telemetry_id']}] {t['timestamp'].replace('T', ' ')} | {fid_part}"
                        f"{t['drone_id']} | {t['zone']} | lat={t['latitude']}, lon={t['longitude']}, "
                        f"alt={t['altitude_m']}m, speed={t['speed_mps']}m/s | Source: {source_label(t['source_type'])}"
                    )
                return "\n".join(lines)

            if frames:
                lines.append(
                    "No drone telemetry was recorded for the matching frame(s) "
                    "(telemetry is optional and not invented for video-only records):"
                )
                lines.extend(self._format_frame_line(f) for f in frames)
                return "\n".join(lines)

            return "No matching telemetry records were found in the database."

        if not frames:
            criteria = []
            if scope_name:
                criteria.append(f"source={scope_name}")
            if location:
                criteria.append(f"location={location}")
            if time_spec:
                criteria.append("requested time window")
            suffix = f" ({', '.join(criteria)})" if criteria else ""
            prefix = f"{' | '.join(header_notes)}\n" if header_notes else ""
            return f"{prefix}No matching records found in the database for your query{suffix}."

        # Group/label clearly so simulated, actual video, and mock outputs are never conflated
        present_sources = sorted({source_label(f["source_type"]) for f in frames})
        lines = []
        if header_notes:
            lines.append(" | ".join(header_notes))
        lines.append(
            f"Found {len(frames)} matching record(s) via `{tool_used}` "
            f"[Sources: {'; '.join(present_sources)}]:"
        )
        for f in frames:
            lines.append(self._format_frame_line(f))
        return "\n".join(lines)

    def _maybe_enhance_with_llm(
        self,
        question: str,
        deterministic_answer: str,
        frames: List[dict],
        telemetry_rows: List[dict],
    ) -> Tuple[str, bool, str]:
        if not self.use_llm or self.llm_client is None:
            return deterministic_answer, False, "Deterministic mode (LLM not enabled)"

        available, status = self.llm_client.is_available()
        if not available:
            return deterministic_answer, False, f"{status}; answered deterministically from SQLite"

        if not frames and not telemetry_rows:
            return deterministic_answer, False, f"{status}; no records to summarize"

        try:
            summary = self.llm_client.summarize(question, deterministic_answer)
            combined = f"{summary}\n\nGrounded Records:\n{deterministic_answer}"
            return combined, True, status
        except Exception as exc:  # pragma: no cover - defensive fallback
            return deterministic_answer, False, f"LLM synthesis failed ({exc}); answered deterministically"
