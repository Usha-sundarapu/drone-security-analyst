"""SQLite storage layer: schema, inserts and queries."""
from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.config import EVENT_STATUSES
from src.models import FrameRecord, SecurityEvent, TelemetryRecord, format_ts

SCHEMA = """
CREATE TABLE IF NOT EXISTS telemetry (
    telemetry_id TEXT PRIMARY KEY,
    timestamp    TEXT NOT NULL,
    drone_id     TEXT NOT NULL,
    latitude     REAL NOT NULL,
    longitude    REAL NOT NULL,
    altitude_m   REAL NOT NULL,
    speed_mps    REAL NOT NULL,
    zone         TEXT NOT NULL,
    source_type  TEXT NOT NULL DEFAULT 'simulated'
);
CREATE TABLE IF NOT EXISTS frames (
    frame_id     TEXT PRIMARY KEY,
    timestamp    TEXT NOT NULL,
    location     TEXT NOT NULL,
    description  TEXT NOT NULL,
    telemetry_id TEXT REFERENCES telemetry(telemetry_id),
    source_type  TEXT NOT NULL DEFAULT 'simulated',
    frame_path   TEXT,
    video_file   TEXT
);
CREATE TABLE IF NOT EXISTS frame_objects (
    frame_id    TEXT NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
    object_name TEXT NOT NULL,
    category    TEXT NOT NULL,
    PRIMARY KEY (frame_id, object_name)
);
CREATE TABLE IF NOT EXISTS object_confidences (
    frame_id    TEXT NOT NULL,
    object_name TEXT NOT NULL,
    confidence  REAL NOT NULL,
    PRIMARY KEY (frame_id, object_name),
    FOREIGN KEY (frame_id, object_name) REFERENCES frame_objects(frame_id, object_name) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS security_events (
    event_id        TEXT PRIMARY KEY,
    frame_id        TEXT NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
    timestamp       TEXT NOT NULL,
    location        TEXT NOT NULL,
    event_type      TEXT NOT NULL,
    severity        TEXT NOT NULL,
    description     TEXT NOT NULL,
    alert_ready     INTEGER NOT NULL DEFAULT 0,
    source_type     TEXT NOT NULL DEFAULT 'simulated',
    status          TEXT NOT NULL DEFAULT 'NEW',
    rule_key        TEXT,
    evidence        TEXT,
    acknowledged_at TEXT,
    resolved_at     TEXT,
    updated_at      TEXT
);
CREATE INDEX IF NOT EXISTS idx_telemetry_ts   ON telemetry(timestamp);
CREATE INDEX IF NOT EXISTS idx_telemetry_zone ON telemetry(zone);
CREATE INDEX IF NOT EXISTS idx_frames_ts      ON frames(timestamp);
CREATE INDEX IF NOT EXISTS idx_frames_loc     ON frames(location);
CREATE INDEX IF NOT EXISTS idx_frames_src     ON frames(source_type);
CREATE INDEX IF NOT EXISTS idx_objects_name   ON frame_objects(object_name);
CREATE INDEX IF NOT EXISTS idx_objects_cat    ON frame_objects(category);
CREATE INDEX IF NOT EXISTS idx_events_ts      ON security_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_frame   ON security_events(frame_id);
"""

_FRAME_SELECT = """
SELECT f.frame_id, f.timestamp, f.location, f.description, f.source_type, f.frame_path,
       f.video_file, f.telemetry_id, t.drone_id, t.latitude, t.longitude, t.altitude_m, t.speed_mps
FROM frames f LEFT JOIN telemetry t ON t.telemetry_id = f.telemetry_id
"""


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


class Database:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA)
            self._migrate_schema(conn)

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        """Safely add Stage 2 and Stage 4 columns/indexes to an existing database."""
        if "video_file" not in _table_columns(conn, "frames"):
            conn.execute("ALTER TABLE frames ADD COLUMN video_file TEXT")

        event_cols = _table_columns(conn, "security_events")
        if "status" not in event_cols:
            conn.execute("ALTER TABLE security_events ADD COLUMN status TEXT NOT NULL DEFAULT 'NEW'")
        if "rule_key" not in event_cols:
            conn.execute("ALTER TABLE security_events ADD COLUMN rule_key TEXT")
        if "evidence" not in event_cols:
            conn.execute("ALTER TABLE security_events ADD COLUMN evidence TEXT")
        if "acknowledged_at" not in event_cols:
            conn.execute("ALTER TABLE security_events ADD COLUMN acknowledged_at TEXT")
        if "resolved_at" not in event_cols:
            conn.execute("ALTER TABLE security_events ADD COLUMN resolved_at TEXT")
        if "updated_at" not in event_cols:
            conn.execute("ALTER TABLE security_events ADD COLUMN updated_at TEXT")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_events_status ON security_events(status)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_events_sev ON security_events(severity)")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_events_rule_key ON security_events(rule_key)")

    # ---- inserts (INSERT OR IGNORE => safe to load repeatedly) ----
    def load_dataset(self, telemetry: Iterable[TelemetryRecord], frames: Iterable[FrameRecord],
                     events: Iterable[SecurityEvent]) -> Dict[str, int]:
        """Insert records in one transaction. Returns number of NEW rows per table."""
        counts = {"telemetry": 0, "frames": 0, "frame_objects": 0, "security_events": 0}
        with self.connection() as conn:
            for t in telemetry:
                counts["telemetry"] += conn.execute(
                    "INSERT OR IGNORE INTO telemetry VALUES (?,?,?,?,?,?,?,?,?)",
                    (t.telemetry_id, format_ts(t.timestamp), t.drone_id, t.latitude, t.longitude,
                     t.altitude_m, t.speed_mps, t.zone, t.source_type)).rowcount
            for f in frames:
                counts["frames"] += conn.execute(
                    "INSERT OR IGNORE INTO frames "
                    "(frame_id, timestamp, location, description, telemetry_id, source_type, frame_path, video_file) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (f.frame_id, format_ts(f.timestamp), f.location, f.description,
                     f.telemetry_id, f.source_type, f.frame_path, f.video_file)).rowcount
                for o in f.objects:
                    counts["frame_objects"] += conn.execute(
                        "INSERT OR IGNORE INTO frame_objects (frame_id, object_name, category) "
                        "VALUES (?,?,?)",
                        (f.frame_id, o.name, o.category)).rowcount
                    if o.confidence is not None:
                        conn.execute(
                            "INSERT OR IGNORE INTO object_confidences (frame_id, object_name, confidence) "
                            "VALUES (?,?,?)",
                            (f.frame_id, o.name, o.confidence),
                        )
            for e in events:
                counts["security_events"] += self._insert_event_row(conn, e)
        return counts

    @staticmethod
    def _insert_event_row(conn: sqlite3.Connection, e: SecurityEvent) -> int:
        return conn.execute(
            "INSERT OR IGNORE INTO security_events "
            "(event_id, frame_id, timestamp, location, event_type, severity, description, "
            "alert_ready, source_type, status, rule_key, evidence, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                e.event_id,
                e.frame_id,
                format_ts(e.timestamp),
                e.location,
                e.event_type,
                e.severity,
                e.description,
                int(e.alert_ready),
                e.source_type,
                e.status,
                e.rule_key,
                e.evidence,
                format_ts(datetime.now()),
            ),
        ).rowcount

    def insert_security_events(self, events: Iterable[SecurityEvent]) -> int:
        """Persist new security events with duplicate prevention via event_id and rule_key."""
        inserted = 0
        with self.connection() as conn:
            for e in events:
                inserted += self._insert_event_row(conn, e)
        return inserted

    # ---- queries ----
    def table_names(self) -> List[str]:
        with self.connection() as conn:
            rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        return sorted(r["name"] for r in rows)

    def count_rows(self) -> Dict[str, int]:
        with self.connection() as conn:
            return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in ("telemetry", "frames", "frame_objects", "security_events")}

    def get_telemetry(self, zone: Optional[str] = None, limit: Optional[int] = None,
                      start: Optional[datetime] = None, end: Optional[datetime] = None) -> List[dict]:
        where, params = [], []
        if zone:
            where.append("lower(zone) LIKE ?")
            params.append(f"%{zone.lower()}%")
        if start:
            where.append("timestamp >= ?")
            params.append(format_ts(start))
        if end:
            where.append("timestamp <= ?")
            params.append(format_ts(end))
        sql = "SELECT * FROM telemetry" + (" WHERE " + " AND ".join(where) if where else "")
        sql += " ORDER BY timestamp ASC"
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        with self.connection() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_frame_by_id(self, frame_id: str) -> Optional[dict]:
        sql = _FRAME_SELECT + " WHERE lower(f.frame_id) = ?"
        with self.connection() as conn:
            row = conn.execute(sql, (frame_id.lower(),)).fetchone()
            if not row:
                return None
            d = dict(row)
            objs = self._fetch_frame_objects(conn, [d["frame_id"]])
            d["objects"] = objs.get(d["frame_id"], [])
            return d

    def get_locations(self) -> List[str]:
        with self.connection() as conn:
            rows = conn.execute("SELECT DISTINCT location FROM frames ORDER BY location ASC").fetchall()
        return [r["location"] for r in rows]

    def search_frames(self, tokens: Optional[List[str]] = None, location: Optional[str] = None,
                      category: Optional[str] = None, start: Optional[datetime] = None,
                      end: Optional[datetime] = None, limit: Optional[int] = None,
                      source_type: Optional[str] = None,
                      source_types: Optional[Iterable[str]] = None,
                      video_file: Optional[str] = None) -> List[dict]:
        """All filters are ANDed. Every token must match the description, location or an object name."""
        where, params = [], []
        for tok in tokens or []:
            like = f"%{tok.lower()}%"
            where.append("(lower(f.description) LIKE ? OR lower(f.location) LIKE ? OR EXISTS "
                         "(SELECT 1 FROM frame_objects o WHERE o.frame_id = f.frame_id "
                         "AND lower(o.object_name) LIKE ?))")
            params += [like, like, like]
        if location:
            where.append("lower(f.location) LIKE ?")
            params.append(f"%{location.lower()}%")
        if category:
            where.append("EXISTS (SELECT 1 FROM frame_objects o WHERE o.frame_id = f.frame_id "
                         "AND o.category = ?)")
            params.append(category)
        if start:
            where.append("f.timestamp >= ?")
            params.append(format_ts(start))
        if end:
            where.append("f.timestamp <= ?")
            params.append(format_ts(end))
        if source_type:
            where.append("f.source_type = ?")
            params.append(source_type)
        if source_types is not None:
            st_list = list(source_types)
            if not st_list:
                return []
            placeholders = ",".join("?" for _ in st_list)
            where.append(f"f.source_type IN ({placeholders})")
            params.extend(st_list)
        if video_file:
            where.append("lower(f.video_file) LIKE ?")
            params.append(f"%{video_file.lower()}%")
        sql = _FRAME_SELECT + (" WHERE " + " AND ".join(where) if where else "")
        sql += " ORDER BY f.timestamp ASC, f.frame_id ASC"
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        with self.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            if not rows:
                return []
            objects_by_frame = self._fetch_frame_objects(conn, [r["frame_id"] for r in rows])
            results = []
            for r in rows:
                d = dict(r)
                d["objects"] = objects_by_frame.get(d["frame_id"], [])
                results.append(d)
            return results

    @staticmethod
    def _fetch_frame_objects(conn: sqlite3.Connection, frame_ids: List[str]) -> Dict[str, List[dict]]:
        objects_by_frame: Dict[str, List[dict]] = {fid: [] for fid in frame_ids}
        chunk_size = 500
        for i in range(0, len(frame_ids), chunk_size):
            chunk = frame_ids[i:i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            obj_rows = conn.execute(
                f"SELECT o.frame_id, o.object_name, o.category, c.confidence "
                f"FROM frame_objects o "
                f"LEFT JOIN object_confidences c "
                f"  ON c.frame_id = o.frame_id AND c.object_name = o.object_name "
                f"WHERE o.frame_id IN ({placeholders}) ORDER BY o.rowid ASC",
                chunk,
            ).fetchall()
            for o in obj_rows:
                entry = {"name": o["object_name"], "category": o["category"]}
                if o["confidence"] is not None:
                    entry["confidence"] = o["confidence"]
                objects_by_frame[o["frame_id"]].append(entry)
        return objects_by_frame

    def get_events(self, alert_ready_only: bool = False, frame_id: Optional[str] = None,
                   location: Optional[str] = None, severity: Optional[str] = None,
                   status: Optional[str] = None, start: Optional[datetime] = None,
                   end: Optional[datetime] = None, event_type: Optional[str] = None,
                   source_type: Optional[str] = None) -> List[dict]:
        where, params = [], []
        if alert_ready_only:
            where.append("alert_ready = 1")
        if frame_id:
            where.append("frame_id = ?")
            params.append(frame_id)
        if location:
            where.append("lower(location) LIKE ?")
            params.append(f"%{location.lower()}%")
        if severity:
            sev_up = severity.upper()
            if sev_up == "LOW":
                where.append("upper(severity) IN ('LOW', 'INFO')")
            else:
                where.append("upper(severity) = ?")
                params.append(sev_up)
        if status:
            where.append("upper(status) = ?")
            params.append(status.upper())
        if start:
            where.append("timestamp >= ?")
            params.append(format_ts(start))
        if end:
            where.append("timestamp <= ?")
            params.append(format_ts(end))
        if event_type:
            where.append("lower(event_type) = ?")
            params.append(event_type.lower())
        if source_type:
            where.append("source_type = ?")
            params.append(source_type)
        sql = "SELECT * FROM security_events" + (" WHERE " + " AND ".join(where) if where else "")
        sql += " ORDER BY timestamp ASC, event_id ASC"
        with self.connection() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_event_by_id(self, event_id: str) -> Optional[dict]:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM security_events WHERE event_id = ?", (event_id,)).fetchone()
        return dict(row) if row else None

    def update_event_status(self, event_id: str, new_status: str) -> bool:
        status_up = new_status.strip().upper()
        if status_up not in EVENT_STATUSES:
            raise ValueError(f"Invalid status '{new_status}'. Expected one of {EVENT_STATUSES}.")
        now_ts = format_ts(datetime.now())
        with self.connection() as conn:
            if status_up == "ACKNOWLEDGED":
                cur = conn.execute(
                    "UPDATE security_events SET status = ?, acknowledged_at = COALESCE(acknowledged_at, ?), "
                    "updated_at = ? WHERE event_id = ?",
                    (status_up, now_ts, now_ts, event_id),
                )
            elif status_up == "RESOLVED":
                cur = conn.execute(
                    "UPDATE security_events SET status = ?, resolved_at = COALESCE(resolved_at, ?), "
                    "updated_at = ? WHERE event_id = ?",
                    (status_up, now_ts, now_ts, event_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE security_events SET status = ?, updated_at = ? WHERE event_id = ?",
                    (status_up, now_ts, event_id),
                )
            return cur.rowcount > 0


def tokenize(query: str) -> List[str]:
    return re.findall(r"\w+", query.lower())
