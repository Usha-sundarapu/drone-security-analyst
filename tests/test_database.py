import sqlite3
from datetime import datetime

import pytest

from src.simulator import build_sample_dataset
from src.telemetry import TelemetrySimulator


def test_database_initialization(db):
    assert not db.path.exists()
    db.init_schema()
    assert db.path.exists()
    assert {"telemetry", "frames", "frame_objects", "security_events"} <= set(db.table_names())


def test_init_is_idempotent(db):
    db.init_schema()
    db.init_schema()
    assert db.count_rows()["frames"] == 0


def test_sample_data_insertion(indexer):
    telemetry, frames, events = build_sample_dataset()
    counts = indexer.load_sample_data()
    assert counts["telemetry"] == len(telemetry)
    assert counts["frames"] == len(frames)
    assert counts["security_events"] == len(events)
    assert indexer.db.count_rows()["frames"] == len(frames)


def test_duplicate_prevention(indexer):
    indexer.load_sample_data()
    before = indexer.db.count_rows()
    second = indexer.load_sample_data()
    assert second == {"telemetry": 0, "frames": 0, "frame_objects": 0, "security_events": 0}
    assert indexer.db.count_rows() == before


def test_all_records_marked_simulated(loaded):
    assert all(f["source_type"] == "simulated" for f in loaded.db.search_frames())
    assert all(e["source_type"] == "simulated" for e in loaded.db.get_events())


def test_foreign_keys_enforced(indexer):
    with pytest.raises(sqlite3.IntegrityError):
        with indexer.db.connection() as conn:
            conn.execute("INSERT INTO frame_objects VALUES ('NOPE','x','other')")


def test_telemetry_is_deterministic():
    ts = datetime(2025, 1, 15, 12, 0)
    a = TelemetrySimulator().record_for("TEL-X", ts, "Garage")
    b = TelemetrySimulator().record_for("TEL-X", ts, "Garage")
    assert a == b
