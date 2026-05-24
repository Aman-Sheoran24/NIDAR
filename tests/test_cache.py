from src.telemetry.cache import TelemetryCache


def test_nearest_picks_closer_sample():
    c = TelemetryCache()
    c.push(1.0, "ATTITUDE", {"roll": 0.1})
    c.push(2.0, "ATTITUDE", {"roll": 0.2})
    c.push(3.0, "ATTITUDE", {"roll": 0.3})
    assert c.nearest(1.1)["roll"] == 0.1
    assert c.nearest(1.6)["roll"] == 0.2
    assert c.nearest(5.0)["roll"] == 0.3


def test_snapshot_merges_payloads():
    c = TelemetryCache()
    c.push(1.0, "GLOBAL_POSITION_INT", {"lat": 28.6, "lon": 77.2})
    c.push(1.1, "ATTITUDE", {"roll": 0.05})
    snap = c.snapshot()
    assert snap["lat"] == 28.6 and snap["roll"] == 0.05
