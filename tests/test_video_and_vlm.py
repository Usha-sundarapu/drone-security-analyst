import json
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

import app
from src.config import SOURCE_SIMULATED, SOURCE_VIDEO_MOCK, SOURCE_VIDEO_VLM
from src.database import Database
from src.frame_indexer import FrameIndexer
from src.models import DetectedObject
from src.video_processor import VideoProcessingError, VideoProcessor, process_video
from src.vlm_analyzer import MockVLMAnalyzer, OllamaVLMAnalyzer, parse_vlm_text


def _create_synthetic_video(
    path: Path,
    fps: float = 10.0,
    duration_seconds: float = 6.0,
    width: int = 160,
    height: int = 120,
) -> Path:
    """Create a small synthetic MP4 video for automated tests."""
    total_frames = int(round(fps * duration_seconds))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to initialize OpenCV VideoWriter for synthetic test video"
    try:
        for i in range(total_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (i * 4) % 255
            frame[:, :, 1] = 80
            cv2.putText(frame, f"F{i}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_video_validation_missing_and_corrupted(tmp_path):
    proc = VideoProcessor(frames_dir=tmp_path / "frames")

    with pytest.raises(VideoProcessingError, match="not found"):
        proc.get_metadata(tmp_path / "missing.mp4")

    bad_file = tmp_path / "corrupted.mp4"
    bad_file.write_bytes(b"not a real video file")
    with pytest.raises(VideoProcessingError):
        proc.get_metadata(bad_file)

    video = _create_synthetic_video(tmp_path / "ok.mp4", fps=10.0, duration_seconds=2.0)
    with pytest.raises(VideoProcessingError, match="positive"):
        proc.extract_frames(video, interval_seconds=0)


def test_video_metadata_extraction(tmp_path):
    video = _create_synthetic_video(tmp_path / "sample.mp4", fps=10.0, duration_seconds=5.0, width=160, height=120)
    proc = VideoProcessor(frames_dir=tmp_path / "frames")

    meta = proc.get_metadata(video)
    assert meta.filename == "sample.mp4"
    assert meta.fps == pytest.approx(10.0, rel=0.05)
    assert meta.frame_count == 50
    assert meta.duration_seconds == pytest.approx(5.0, rel=0.05)
    assert meta.width == 160
    assert meta.height == 120


def test_frame_extraction_timestamps_ids_and_storage(tmp_path):
    video = _create_synthetic_video(tmp_path / "gate_clip.mp4", fps=10.0, duration_seconds=6.0)
    out_dir = tmp_path / "frames"
    proc = VideoProcessor(frames_dir=out_dir)
    start_ts = datetime(2025, 1, 15, 14, 0, 0)

    meta, extracted, run_dir = proc.extract_frames(
        video, interval_seconds=2.0, start_time=start_ts, output_dir=out_dir
    )

    # 6.0s at 10 fps = 60 frames; interval 2.0s => frame indices 0, 20, 40 (3 frames, not all 60)
    assert len(extracted) == 3
    assert [f.frame_index for f in extracted] == [0, 20, 40]
    assert [f.timestamp for f in extracted] == [
        datetime(2025, 1, 15, 14, 0, 0),
        datetime(2025, 1, 15, 14, 0, 2),
        datetime(2025, 1, 15, 14, 0, 4),
    ]

    # Unique frame IDs and readable saved JPEG files in organized run directory
    ids = [f.frame_id for f in extracted]
    assert len(set(ids)) == 3
    assert run_dir.parent == out_dir
    for f in extracted:
        assert f.image_path.is_file()
        assert f.image_path.parent == run_dir
        img = cv2.imread(str(f.image_path))
        assert img is not None and img.shape[:2] == (meta.height, meta.width)

    # Second run on same video generates distinct frame IDs (no overwrite/collision)
    _, extracted_2, _ = proc.extract_frames(
        video, interval_seconds=2.0, start_time=start_ts, output_dir=out_dir
    )
    assert set(ids).isdisjoint({f.frame_id for f in extracted_2})


def test_database_migration_preserves_stage1_and_inserts_video_frames(tmp_path):
    # Create a Stage-1-only database without video_file or confidence columns
    legacy_db_path = tmp_path / "legacy_stage1.db"
    conn = sqlite3.connect(str(legacy_db_path))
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

    idx = FrameIndexer(Database(legacy_db_path))
    idx.initialize()
    idx.load_sample_data()
    stage1_count = idx.db.count_rows()["frames"]
    assert stage1_count > 0

    video = _create_synthetic_video(tmp_path / "patrol.mp4", fps=10.0, duration_seconds=4.0)
    mock_vlm = MockVLMAnalyzer(
        responder=lambda p, ctx: (
            "Red pickup truck parked near north gate",
            (DetectedObject("red pickup truck", "vehicle"),),
        )
    )
    summary = process_video(
        video_path=video,
        indexer=idx,
        analyzer=mock_vlm,
        interval_seconds=2.0,
        start_time=datetime(2025, 2, 1, 9, 0, 0),
        location="North Gate",
        output_dir=tmp_path / "frames",
    )

    assert summary.frames_extracted == 2
    assert summary.frames_analyzed == 2
    assert summary.frames_stored == 2
    assert idx.db.count_rows()["frames"] == stage1_count + 2

    # Simulated records remain intact and distinguishable
    sim_frames = idx.db.search_frames(source_type=SOURCE_SIMULATED)
    assert len(sim_frames) == stage1_count

    mock_frames = idx.db.search_frames(source_type=SOURCE_VIDEO_MOCK)
    assert len(mock_frames) == 2
    for mf in mock_frames:
        assert mf["telemetry_id"] is None  # telemetry not invented
        assert mf["video_file"] == "patrol.mp4"
        assert Path(mf["frame_path"]).is_file()
        assert mf["description"].startswith("[MOCK VLM - TEST ONLY]")


def test_search_extracted_video_frames(indexer, tmp_path):
    indexer.load_sample_data()
    video = _create_synthetic_video(tmp_path / "yard_cam.mp4", fps=10.0, duration_seconds=4.0)

    def responder(path: Path, _ctx):
        if path.name.endswith("000000.jpg"):
            return "Yellow forklift stopped beside loading dock", (DetectedObject("yellow forklift", "vehicle"),)
        return "Person walking across loading dock", (DetectedObject("person", "person"),)

    process_video(
        video_path=video,
        indexer=indexer,
        analyzer=MockVLMAnalyzer(responder=responder),
        interval_seconds=2.0,
        start_time=datetime(2025, 3, 10, 15, 30, 0),
        location="Loading Dock",
        output_dir=tmp_path / "frames",
    )

    # Search by object, description, location, and timestamp through existing FrameIndexer
    forklift_hits = indexer.search_by_object("yellow forklift")
    assert len(forklift_hits) == 1
    assert forklift_hits[0]["location"] == "Loading Dock"
    assert forklift_hits[0]["video_file"] == "yard_cam.mp4"

    # Existing Stage 1 + Stage 2 records are both searchable together
    person_hits = indexer.person_frames()
    assert any(f["source_type"] == SOURCE_SIMULATED for f in person_hits)
    assert any(f["source_type"] == SOURCE_VIDEO_MOCK for f in person_hits)

    loc_hits = indexer.search_by_location("Loading Dock")
    assert len(loc_hits) == 2

    time_hits = indexer.search_by_time_range(datetime(2025, 3, 10, 15, 30, 1), datetime(2025, 3, 10, 15, 30, 5))
    assert len(time_hits) == 1
    assert "Person walking" in time_hits[0]["description"]

    # search_videos excludes mock records unless include_mock=True
    assert indexer.search_videos(query="forklift", include_mock=False) == []
    assert len(indexer.search_videos(query="forklift", include_mock=True)) == 1


def test_vlm_unavailable_does_not_crash_or_fabricate(indexer, tmp_path):
    video = _create_synthetic_video(tmp_path / "offline.mp4", fps=10.0, duration_seconds=4.0)
    # Point Ollama to an unused local port / unreachable endpoint
    offline_vlm = OllamaVLMAnalyzer(model_name="moondream", base_url="http://127.0.0.1:1")

    avail, msg = offline_vlm.is_available()
    assert avail is False
    assert "not reachable" in msg.lower()

    summary = process_video(
        video_path=video,
        indexer=indexer,
        analyzer=offline_vlm,
        interval_seconds=2.0,
        output_dir=tmp_path / "frames",
    )

    assert summary.vlm_available is False
    assert summary.frames_extracted == 2
    assert summary.frames_analyzed == 0
    assert summary.frames_stored == 0
    assert indexer.db.count_rows()["frames"] == 0
    assert summary.errors


def test_ollama_analyzer_parses_real_style_json_and_plain_text(monkeypatch, indexer, tmp_path):
    video = _create_synthetic_video(tmp_path / "real_vlm_sim.mp4", fps=10.0, duration_seconds=4.0)
    responses = [
        json.dumps({
            "message": {
                "content": json.dumps({
                    "description": "Silver hatchback parked near east perimeter fence",
                    "objects": [
                        {"name": "silver hatchback", "category": "vehicle", "confidence": 0.91},
                        {"name": "chain-link fence", "category": "other"},
                    ],
                })
            }
        }),
        json.dumps({
            "message": {
                "content": "Empty paved driveway with trees in the background."
            }
        }),
    ]

    analyzer = OllamaVLMAnalyzer(model_name="moondream")

    def fake_http(path, payload=None, timeout=None):
        if path == "/api/tags":
            return {"models": [{"name": "moondream:latest"}]}
        return json.loads(responses.pop(0))

    monkeypatch.setattr(analyzer, "_http_json", fake_http)

    summary = process_video(
        video_path=video,
        indexer=indexer,
        analyzer=analyzer,
        interval_seconds=2.0,
        start_time=datetime(2025, 4, 1, 8, 0, 0),
        location="East Perimeter",
        output_dir=tmp_path / "frames",
    )

    assert summary.vlm_available is True
    assert summary.frames_analyzed == 2
    assert summary.frames_stored == 2

    real_frames = indexer.search_videos(include_mock=False)
    assert len(real_frames) == 2
    assert all(f["source_type"] == SOURCE_VIDEO_VLM for f in real_frames)

    # First frame has explicit confidence only for the object that returned it
    first_objs = {o["name"]: o for o in real_frames[0]["objects"]}
    assert first_objs["silver hatchback"]["category"] == "vehicle"
    assert first_objs["silver hatchback"]["confidence"] == pytest.approx(0.91)
    assert "confidence" not in first_objs["chain-link fence"]

    # Second frame returned plain text: description preserved, no fabricated objects
    assert real_frames[1]["description"] == "Empty paved driveway with trees in the background."
    assert real_frames[1]["objects"] == []


def test_parse_vlm_text_strips_fences_and_never_invents_objects():
    desc, objs = parse_vlm_text(
        '```json\n{"description": "Guard near gate", "objects": [{"name": "guard", "category": "person"}]}\n```'
    )
    assert desc == "Guard near gate"
    assert objs == (DetectedObject("guard", "person", None),)


def test_cli_process_video_and_search_videos(tmp_path, capsys):
    db_path = tmp_path / "cli_test.db"
    video = _create_synthetic_video(tmp_path / "cli_clip.mp4", fps=10.0, duration_seconds=4.0)
    frames_dir = tmp_path / "cli_frames"

    rc = app.main([
        "--db", str(db_path),
        "process-video",
        "--input", str(video),
        "--interval", "2",
        "--start-time", "2025-05-01 10:00:00",
        "--output-dir", str(frames_dir),
        "--location", "South Gate",
        "--provider", "mock",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "cli_clip.mp4" in out
    assert "Frames extracted    : 2" in out
    assert "Frames stored in DB : 2" in out

    rc2 = app.main([
        "--db", str(db_path),
        "search-videos",
        "--query", "vehicle",
        "--location", "South Gate",
        "--include-mock",
    ])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "video_vlm_mock" in out2
    assert "South Gate" in out2
