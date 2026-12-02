import sqlite3
from datetime import datetime
from pathlib import Path

from streamlit.testing.v1 import AppTest

import app
from src.alert_engine import AlertEngine
from src.config import (
    EVENT_STATUS_ACKNOWLEDGED,
    EVENT_STATUS_NEW,
    EVENT_STATUS_RESOLVED,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
    SOURCE_SIMULATED,
    SOURCE_VIDEO_VLM,
)
from src.database import Database
from src.frame_indexer import FrameIndexer
from src.models import DetectedObject, FrameRecord
from src.security_agent import SecurityAnalystAgent


def _insert_frame(indexer: FrameIndexer, frame_id: str, ts: datetime, loc: str, desc: str,
                  objs=(), source_type: str = SOURCE_VIDEO_VLM) -> None:
    indexer.load_records(
        telemetry=(),
        frames=[
            FrameRecord(
                frame_id=frame_id,
                timestamp=ts,
                location=loc,
                description=desc,
                objects=tuple(objs),
                telemetry_id=None,
                source_type=source_type,
                video_file="cam.mp4" if source_type == SOURCE_VIDEO_VLM else None,
            )
        ],
        events=(),
    )


def test_event_detection_rules_and_no_false_positives_on_single_object(indexer):
    # Benign single-object frames with NO supporting suspicious evidence -> must NOT create alerts
    _insert_frame(
        indexer,
        "VID-BENIGN-1",
        datetime(2025, 5, 1, 13, 0, 0),
        "Visitor Parking",
        "Sedan parked in visitor space during afternoon",
        [DetectedObject("sedan", "vehicle")],
    )
    _insert_frame(
        indexer,
        "VID-BENIGN-2",
        datetime(2025, 5, 1, 14, 0, 0),
        "Unspecified",
        "Person standing near doorway",
        [DetectedObject("person", "person")],
    )
    _insert_frame(
        indexer,
        "VID-CLEAR-3",
        datetime(2025, 5, 1, 23, 30, 0),
        "Property Boundary",
        "North fence line clear, no people or vehicles visible",
        [],
    )

    engine = AlertEngine(indexer.db)
    res_benign = engine.run_detection()
    assert res_benign.events_detected == 0
    assert res_benign.events_inserted == 0

    # Frames with supporting evidence -> must trigger specific rules & severities
    _insert_frame(
        indexer,
        "VID-CRIT-1",
        datetime(2025, 5, 2, 1, 15, 0),
        "Main Gate",
        "Unauthorized intruder climbing over the main gate perimeter fence",
        [DetectedObject("intruder", "person")],
        source_type=SOURCE_VIDEO_VLM,
    )
    _insert_frame(
        indexer,
        "VID-VEH-1",
        datetime(2025, 5, 2, 23, 45, 0),
        "Parking Area",
        "Unmarked van idling in far corner with lights off",
        [DetectedObject("unmarked van", "vehicle")],
        source_type=SOURCE_VIDEO_VLM,
    )
    _insert_frame(
        indexer,
        "VID-MULTI-1",
        datetime(2025, 5, 2, 11, 10, 0),
        "Garage",
        "Two workers and a delivery truck at garage bay",
        [DetectedObject("delivery truck", "vehicle"), DetectedObject("worker", "person")],
        source_type=SOURCE_SIMULATED,
    )

    res = engine.run_detection()
    assert res.events_inserted > 0

    alerts = engine.get_alerts()
    by_type = {a["event_type"]: a for a in alerts}
    assert "unauthorized_person_restricted_area" in by_type
    assert "boundary_movement" in by_type
    assert "nighttime_unusual_activity" in by_type
    assert "suspicious_vehicle_presence" in by_type
    assert "multiple_detections_restricted" in by_type

    # Severity classification checks
    assert by_type["unauthorized_person_restricted_area"]["severity_normalized"] == SEVERITY_CRITICAL
    assert by_type["boundary_movement"]["severity_normalized"] == SEVERITY_CRITICAL

    # Source distinction: video_vlm vs simulated clearly separated
    assert by_type["unauthorized_person_restricted_area"]["source_type"] == SOURCE_VIDEO_VLM
    assert "[VIDEO VLM]" in by_type["unauthorized_person_restricted_area"]["description"]
    assert by_type["multiple_detections_restricted"]["source_type"] == SOURCE_SIMULATED
    assert "[SIMULATED]" in by_type["multiple_detections_restricted"]["description"]


def test_loitering_and_severity_classification(indexer):
    _insert_frame(
        indexer,
        "VID-LOIT-1",
        datetime(2025, 5, 3, 0, 30, 0),
        "Courtyard",
        "Person standing motionless near entrance for an extended period",
        [DetectedObject("person", "person")],
    )
    _insert_frame(
        indexer,
        "VID-DAY-BOUND",
        datetime(2025, 5, 3, 15, 0, 0),
        "Property Boundary",
        "Person walking along the east fence",
        [DetectedObject("person", "person")],
    )

    engine = AlertEngine(indexer.db)
    engine.run_detection()

    loit = engine.db.get_events(frame_id="VID-LOIT-1", event_type="person_loitering")
    assert len(loit) == 1
    assert loit[0]["severity"] == SEVERITY_HIGH

    bound = engine.db.get_events(frame_id="VID-DAY-BOUND", event_type="boundary_movement")
    assert len(bound) == 1
    assert bound[0]["severity"] == SEVERITY_MEDIUM


def test_duplicate_alert_prevention_and_stage1_preservation(loaded):
    engine = AlertEngine(loaded.db)
    stage1_before = loaded.db.get_events()
    assert len(stage1_before) == 3

    first = engine.run_detection()
    assert first.events_inserted > 0

    second = engine.run_detection()
    assert second.events_inserted == 0
    assert second.duplicates_skipped == second.events_detected

    # Stage 1 original events EVT-0001..EVT-0003 are preserved
    ids = {e["event_id"] for e in loaded.db.get_events()}
    assert {"EVT-0001", "EVT-0002", "EVT-0003"} <= ids


def test_alert_persistence_filtering_acknowledge_and_resolve(loaded):
    engine = AlertEngine(loaded.db)
    engine.run_detection()

    high_alerts = engine.get_alerts(severity=SEVERITY_HIGH, status=EVENT_STATUS_NEW)
    assert high_alerts
    target_id = high_alerts[0]["event_id"]

    # Acknowledge
    assert engine.acknowledge_alert(target_id) is True
    ack_row = engine.db.get_event_by_id(target_id)
    assert ack_row["status"] == EVENT_STATUS_ACKNOWLEDGED
    assert ack_row["acknowledged_at"] is not None

    # Filter by ACKNOWLEDGED
    ack_list = engine.get_alerts(status=EVENT_STATUS_ACKNOWLEDGED)
    assert any(a["event_id"] == target_id for a in ack_list)

    # Resolve
    assert engine.resolve_alert(target_id) is True
    res_row = engine.db.get_event_by_id(target_id)
    assert res_row["status"] == EVENT_STATUS_RESOLVED
    assert res_row["resolved_at"] is not None

    # Date filtering
    jan16 = engine.get_alerts(
        start=datetime(2025, 1, 16, 0, 0, 0),
        end=datetime(2025, 1, 16, 23, 59, 59),
    )
    assert jan16
    assert all(a["timestamp"].startswith("2025-01-16") for a in jan16)


def test_legacy_stage1_db_migration_for_stage4_columns(tmp_path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE telemetry (
            telemetry_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, drone_id TEXT NOT NULL,
            latitude REAL NOT NULL, longitude REAL NOT NULL, altitude_m REAL NOT NULL,
            speed_mps REAL NOT NULL, zone TEXT NOT NULL, source_type TEXT NOT NULL DEFAULT 'simulated'
        );
        CREATE TABLE frames (
            frame_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, location TEXT NOT NULL,
            description TEXT NOT NULL, telemetry_id TEXT REFERENCES telemetry(telemetry_id),
            source_type TEXT NOT NULL DEFAULT 'simulated', frame_path TEXT
        );
        CREATE TABLE frame_objects (
            frame_id TEXT NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
            object_name TEXT NOT NULL, category TEXT NOT NULL, PRIMARY KEY (frame_id, object_name)
        );
        CREATE TABLE security_events (
            event_id TEXT PRIMARY KEY, frame_id TEXT NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
            timestamp TEXT NOT NULL, location TEXT NOT NULL, event_type TEXT NOT NULL,
            severity TEXT NOT NULL, description TEXT NOT NULL, alert_ready INTEGER NOT NULL DEFAULT 0,
            source_type TEXT NOT NULL DEFAULT 'simulated'
        );
        """
    )
    conn.close()

    idx = FrameIndexer(Database(db_path))
    idx.initialize()
    idx.load_sample_data()
    engine = AlertEngine(idx.db)
    res = engine.run_detection()
    assert res.events_inserted > 0
    assert engine.acknowledge_alert("EVT-0002") is True


def test_dashboard_data_and_agent_integration(loaded):
    engine = AlertEngine(loaded.db)
    engine.run_detection()

    data = engine.get_dashboard_data()
    metrics = data["metrics"]
    assert metrics["total_frames"] == 11
    assert metrics["simulated_frames"] == 11
    assert metrics["video_frames"] == 0
    assert metrics["active_alerts"] > 0
    assert metrics["high_priority_alerts"] > 0

    # Existing Stage 3 agent continues working over Stage 4-migrated DB
    agent = SecurityAnalystAgent(loaded)
    resp = agent.ask("Was anyone loitering?")
    assert any(r["frame_id"] == "FRM-0009" for r in resp.records)


def test_streamlit_dashboard_renders_without_errors(tmp_path, monkeypatch):
    db_path = tmp_path / "dash_test.db"
    monkeypatch.setenv("DRONE_DB_PATH", str(db_path))
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))

    idx = FrameIndexer(Database(db_path))
    idx.initialize()
    idx.load_sample_data()
    AlertEngine(idx.db).run_detection()

    dash_path = Path(__file__).resolve().parent.parent / "dashboard.py"
    at = AppTest.from_file(str(dash_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.metric) == 4
    assert at.metric[0].value == "11"  # Total Detected Frames
    assert at.metric[2].value != "0"   # Active Alerts > 0

    # Test interactive Acknowledge button on Security Alerts tab
    ack_buttons = [b for b in at.button if b.key and b.key.startswith("ack_")]
    assert ack_buttons
    ack_buttons[0].click().run()
    assert not at.exception

    # Test conversational AI agent search inside dashboard without Ollama
    at.text_input[0].set_value("Where was the blue Ford F150 seen?").run()
    ask_btn = [b for b in at.button if b.label == "Ask Security Agent"][0]
    ask_btn.click().run()
    assert not at.exception
    assert any("FRM-0003" in code_el.value for code_el in at.code)


def test_cli_alert_commands(tmp_path, capsys):
    db_path = tmp_path / "cli_alerts.db"
    assert app.main(["--db", str(db_path), "load-sample"]) == 0
    capsys.readouterr()

    assert app.main(["--db", str(db_path), "detect-events"]) == 0
    out = capsys.readouterr().out
    assert "Frames evaluated" in out

    assert app.main(["--db", str(db_path), "acknowledge-alert", "EVT-0002"]) == 0
    assert app.main(["--db", str(db_path), "resolve-alert", "EVT-0002"]) == 0
    out2 = capsys.readouterr().out
    assert "ACKNOWLEDGED" in out2
    assert "RESOLVED" in out2
