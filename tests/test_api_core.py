import sys
from pathlib import Path
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from api.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_panelists_list_and_create(monkeypatch):
    monkeypatch.setattr("api.main._compute_panelist_calendar_availability", lambda email: None)
    res = client.get("/api/v1/panelists")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert isinstance(body["panelists"], list)

    bad = client.post("/api/v1/panelists", json={"name": "", "role": ""})
    assert bad.status_code == 400


def test_scheduled_interviews_endpoint():
    res = client.get("/api/v1/interviews/scheduled")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert isinstance(body["interviews"], list)


def test_schedule_bulk_validation():
    res = client.post("/api/v1/interviews/schedule-bulk", json={})
    assert res.status_code == 400
