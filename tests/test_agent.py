from datetime import datetime

import app
from src.config import SOURCE_SIMULATED, SOURCE_VIDEO_MOCK, SOURCE_VIDEO_VLM
from src.models import DetectedObject, FrameRecord
from src.security_agent import BaseLLMClient, OllamaLLMClient, SecurityAnalystAgent


def _seed_mixed_sources(indexer):
    """Load Stage 1 simulated data plus one actual video_vlm record and one mock record."""
    indexer.load_sample_data()
    real_video_frame = FrameRecord(
        frame_id="VID-gate_cam-000000",
        timestamp=datetime(2025, 4, 1, 8, 15, 0),
        location="Loading Dock",
        description="White box truck reversing into the loading dock bay",
        objects=(
            DetectedObject("white box truck", "vehicle", confidence=0.89),
            DetectedObject("dock worker", "person"),
        ),
        telemetry_id=None,
        source_type=SOURCE_VIDEO_VLM,
        frame_path="data/frames/gate_cam/VID-gate_cam-000000.jpg",
        video_file="gate_cam.mp4",
    )
    mock_video_frame = FrameRecord(
        frame_id="VID-mock_cam-000000",
        timestamp=datetime(2025, 4, 1, 8, 20, 0),
        location="South Gate",
        description="[MOCK VLM - TEST ONLY] Synthetic test sedan near south gate",
        objects=(DetectedObject("test sedan", "vehicle"),),
        telemetry_id=None,
        source_type=SOURCE_VIDEO_MOCK,
        frame_path="data/frames/mock_cam/VID-mock_cam-000000.jpg",
        video_file="mock_cam.mp4",
    )
    indexer.load_records(telemetry=(), frames=[real_video_frame, mock_video_frame], events=())


def test_agent_initialization(loaded):
    agent = SecurityAnalystAgent(loaded)
    assert agent.indexer is loaded
    assert "search_objects" in agent.tools.tool_descriptions()
    assert "get_telemetry" in agent.tools.tool_descriptions()

    empty_resp = agent.ask("   ")
    assert "provide a security question" in empty_resp.answer.lower()


def test_agent_object_and_event_search(loaded):
    agent = SecurityAnalystAgent(loaded)

    ford = agent.ask("Where was the blue Ford F150 seen?")
    assert ford.tool_used in ("search_objects", "search_vehicles")
    assert len(ford.records) == 1
    assert "FRM-0003" in ford.answer
    assert "2025-01-15 12:00:00" in ford.answer
    assert "Garage" in ford.answer
    assert "simulated" in ford.answer.lower()

    loiter = agent.ask("Was anyone loitering?")
    assert any(r["frame_id"] == "FRM-0009" for r in loiter.records)
    assert "FRM-0009" in loiter.answer
    assert "Main Gate" in loiter.answer


def test_agent_timestamp_questions(loaded):
    agent = SecurityAnalystAgent(loaded)

    midnight = agent.ask("What happened around midnight?")
    stamps = [r["timestamp"] for r in midnight.records]
    assert "2025-01-15T23:50:00" in stamps
    assert "2025-01-16T00:01:00" in stamps
    assert "FRM-0009" in midnight.answer

    at_noon = agent.ask("What happened at 12:00?")
    assert any(r["frame_id"] == "FRM-0003" for r in at_noon.records)

    cross_day = agent.ask("Show events between 23:30 and 00:30")
    assert [r["frame_id"] for r in cross_day.records] == ["FRM-0008", "FRM-0009", "FRM-0010"]


def test_agent_location_questions(loaded):
    agent = SecurityAnalystAgent(loaded)

    garage = agent.ask("What happened at the garage?")
    assert garage.tool_used == "search_by_location"
    assert len(garage.records) == 3
    assert all(r["location"] == "Garage" for r in garage.records)

    gate_people = agent.ask("Who was seen at the Main Gate?")
    assert len(gate_people.records) >= 2
    assert all(r["location"] == "Main Gate" for r in gate_people.records)


def test_agent_follow_up_context_person_vehicle_next_and_isolation(loaded):
    agent = SecurityAnalystAgent(loaded)

    # Session A: vehicle follow-ups + telemetry + what happened next
    r1 = agent.ask("Was a blue Ford F150 detected?", session_id="alpha")
    assert [r["frame_id"] for r in r1.records] == ["FRM-0003"]

    r2 = agent.ask("What was the drone telemetry for the same vehicle?", session_id="alpha")
    assert r2.is_follow_up is True
    assert r2.tool_used == "get_telemetry"
    assert len(r2.telemetry) == 1
    assert "DRONE-01" in r2.answer
    assert "FRM-0003" in r2.answer

    r3 = agent.ask("What happened next?", session_id="alpha")
    assert r3.is_follow_up is True
    assert r3.tool_used == "get_next_frames"
    assert r3.records[0]["frame_id"] == "FRM-0004"
    assert "12:30:00" in r3.answer

    # Session B: completely independent conversation about a person at Main Gate
    b1 = agent.ask("Who was at the Main Gate after midnight?", session_id="beta")
    assert [r["frame_id"] for r in b1.records] == ["FRM-0009"]

    b2 = agent.ask("What was that person doing?", session_id="beta")
    assert b2.is_follow_up is True
    assert [r["frame_id"] for r in b2.records] == ["FRM-0009"]
    assert "motionless" in b2.answer.lower()

    # Session C: empty session does not leak alpha or beta context
    c1 = agent.ask("What happened next?", session_id="gamma")
    assert c1.is_follow_up is False
    assert c1.records == ()
    assert "no matching records" in c1.answer.lower()


def test_agent_unavailable_llm_falls_back_gracefully(loaded):
    offline_llm = OllamaLLMClient(model_name="llama3.2", base_url="http://127.0.0.1:1")
    agent = SecurityAnalystAgent(loaded, llm_client=offline_llm, use_llm=True)

    resp = agent.ask("Find the black SUV")
    assert resp.llm_used is False
    assert "unavailable" in resp.llm_status.lower()
    assert len(resp.records) == 1
    assert resp.records[0]["frame_id"] == "FRM-0008"
    assert "FRM-0008" in resp.answer


def test_agent_optional_llm_synthesis_preserves_grounded_records(loaded):
    class FakeAvailableLLM(BaseLLMClient):
        model_name = "fake-local-llm"

        def is_available(self):
            return True, "Fake LLM ready"

        def summarize(self, question: str, grounded_facts: str) -> str:
            return "Summary: A Blue Ford F150 was logged at Garage (FRM-0003) at 2025-01-15 12:00:00."

    agent = SecurityAnalystAgent(loaded, llm_client=FakeAvailableLLM(), use_llm=True)
    resp = agent.ask("Where was the Blue Ford F150?")
    assert resp.llm_used is True
    assert "Summary:" in resp.answer
    assert "Grounded Records:" in resp.answer
    assert "FRM-0003" in resp.answer


def test_agent_no_result_responses(loaded):
    agent = SecurityAnalystAgent(loaded)
    resp = agent.ask("Were any helicopters or drones detected on the roof?")
    assert resp.records == ()
    assert "no matching records found" in resp.answer.lower()


def test_agent_separates_simulated_actual_video_and_mock_records(indexer):
    _seed_mixed_sources(indexer)
    agent = SecurityAnalystAgent(indexer)

    # Actual video query only returns video_vlm, not simulated or mock
    vid_resp = agent.ask("What was detected in the actual video?", session_id="s-vid")
    assert len(vid_resp.records) == 1
    assert vid_resp.records[0]["source_type"] == SOURCE_VIDEO_VLM
    assert "actual video analysis (video_vlm)" in vid_resp.answer
    assert "conf=0.89" in vid_resp.answer
    assert "dock worker [person]" in vid_resp.answer  # no invented confidence for dock worker
    assert "none recorded" in vid_resp.answer.lower()  # no invented telemetry

    # Telemetry follow-up on video-only frame reports none recorded without fabricating telemetry
    tel_resp = agent.ask("What was the telemetry for that vehicle?", session_id="s-vid")
    assert tel_resp.telemetry == ()
    assert "no drone telemetry was recorded" in tel_resp.answer.lower()

    # Simulated-only filter excludes video_vlm and mock
    sim_resp = agent.ask("Show all vehicles in simulated data", session_id="s-sim")
    assert sim_resp.records
    assert all(r["source_type"] == SOURCE_SIMULATED for r in sim_resp.records)

    # Combined vehicle search shows all matching sources clearly labeled
    all_vehicles = agent.ask("Show all vehicles", session_id="s-all")
    sources = {r["source_type"] for r in all_vehicles.records}
    assert {SOURCE_SIMULATED, SOURCE_VIDEO_VLM, SOURCE_VIDEO_MOCK} <= sources
    assert "actual video analysis (video_vlm)" in all_vehicles.answer
    assert "simulated sample record (simulated)" in all_vehicles.answer
    assert "mock VLM test output (video_vlm_mock)" in all_vehicles.answer


def test_cli_ask_command(tmp_path, capsys):
    db_path = tmp_path / "agent_cli.db"
    assert app.main(["--db", str(db_path), "load-sample"]) == 0
    capsys.readouterr()

    rc = app.main(["--db", str(db_path), "ask", "Where was the blue Ford F150 seen?"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "FRM-0003" in out
    assert "Garage" in out
    assert "simulated" in out.lower()
