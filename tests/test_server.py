from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import server


client = TestClient(server.app)


def test_index_serves_clean_html():
    res = client.get("/")
    assert res.status_code == 200
    assert "RoadVision" in res.text
    assert "Inspect a road photo" in res.text


def test_models_endpoint_returns_list():
    res = client.get("/api/models")
    assert res.status_code == 200
    assert isinstance(res.json()["models"], list)


def test_image_rejects_bad_extension_and_empty():
    r1 = client.post("/api/inspect/image", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r1.status_code == 400
    r2 = client.post("/api/inspect/image", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert r2.status_code == 400


def test_path_traversal_blocked():
    r = client.get("/api/media/nonexistent/crop/../../etc/passwd")
    assert r.status_code in (400, 404)


def test_verdict_levels():
    assert server._verdict_for_counts({"D00": 0, "D10": 0, "D20": 0, "D40": 0})["level"] == "clear"
    assert server._verdict_for_counts({"D00": 2, "D10": 0, "D20": 0, "D40": 0})["level"] == "minor"
    assert server._verdict_for_counts({"D00": 1, "D10": 0, "D20": 1, "D40": 0})["level"] == "warning"
    assert server._verdict_for_counts({"D00": 0, "D10": 0, "D20": 0, "D40": 1})["level"] == "critical"
