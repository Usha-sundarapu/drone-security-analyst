from datetime import datetime

from src.frame_indexer import resolve_time_of_day


def test_blue_ford_f150_search(loaded):
    res = loaded.search_by_object("Blue Ford F150")
    assert len(res) == 1
    f = res[0]
    assert f["location"] == "Garage"
    assert f["timestamp"] == "2025-01-15T12:00:00"
    assert f["source_type"] == "simulated"


def test_person_loitering_search(loaded):
    res = loaded.search_by_object("person near main gate")
    loiter = [f for f in res if f["timestamp"] == "2025-01-16T00:01:00"]
    assert loiter
    events = loaded.db.get_events(frame_id=loiter[0]["frame_id"])
    assert events[0]["event_type"] == "loitering" and events[0]["alert_ready"] == 1
    assert events[0]["description"] == "Person loitering at main gate"


def test_location_search(loaded):
    res = loaded.search_by_location("garage")
    assert len(res) >= 2
    assert all(f["location"] == "Garage" for f in res)


def test_vehicle_and_person_queries(loaded):
    vehicles, persons = loaded.vehicle_frames(), loaded.person_frames()
    assert any("Ford F150" in o["name"] for f in vehicles for o in f["objects"])
    assert all(any(o["category"] == "vehicle" for o in f["objects"]) for f in vehicles)
    assert all(any(o["category"] == "person" for o in f["objects"]) for f in persons)


def test_timestamp_search_exact_window(loaded):
    res = loaded.search_at_time("12:00", minutes=5)
    assert [f["timestamp"] for f in res] == ["2025-01-15T12:00:00"]


def test_time_range_search(loaded):
    res = loaded.search_by_time_range(datetime(2025, 1, 15, 12, 0), datetime(2025, 1, 15, 13, 0))
    assert [f["location"] for f in res] == ["Garage", "Garage"]


def test_midnight_resolves_to_next_day():
    assert resolve_time_of_day("00:01") == datetime(2025, 1, 16, 0, 1)
    assert resolve_time_of_day("12:00") == datetime(2025, 1, 15, 12, 0)


def test_midnight_window_crosses_date_boundary_in_order(loaded):
    res = loaded.search_around_midnight(30)
    stamps = [f["timestamp"] for f in res]
    assert "2025-01-15T23:50:00" in stamps and "2025-01-16T00:01:00" in stamps
    assert stamps == sorted(stamps)
    # 23:50 (previous day) comes BEFORE 00:01 even though "00:01" < "23:50" as plain text
    assert stamps.index("2025-01-15T23:50:00") < stamps.index("2025-01-16T00:01:00")


def test_00_01_not_found_on_wrong_date(loaded):
    res = loaded.search_by_time_range(datetime(2025, 1, 15, 0, 0), datetime(2025, 1, 15, 0, 30))
    assert res == []


def test_full_sort_order(loaded):
    stamps = [f["timestamp"] for f in loaded.db.search_frames()]
    assert stamps == sorted(stamps) and stamps[-1].startswith("2025-01-16")
