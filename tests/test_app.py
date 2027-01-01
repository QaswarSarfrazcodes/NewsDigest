"""Web app tests with Flask's test client. Run: pytest -v tests"""
import io
import os
import sys

import pytest
from conftest import BBC, ROOT, write_tsv


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ND_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("ND_WORK", str(tmp_path / "work"))
    monkeypatch.setenv("ND_UPLOADS", str(tmp_path / "up"))
    sys.path.insert(0, os.path.join(ROOT, "webapp"))
    for m in ("app", "config", "db", "runner", "tracking"):
        sys.modules.pop(m, None)
    import app as webapp
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


def upload(client, path, source="tsv", name="test"):
    with open(path, "rb") as f:
        return client.post("/upload", data={"file": (io.BytesIO(f.read()), os.path.basename(path)),
                                            "source": source, "name": name},
                           content_type="multipart/form-data", follow_redirects=True)


def test_home_empty(client):
    r = client.get("/")
    assert r.status_code == 200 and b"No datasets yet" in r.data


def test_upload_run_topic_search(client):
    assert b"Dataset loaded" in upload(client, BBC, name="BBC").data
    r = client.post("/run", data={"dataset_id": 1, "k": 5, "processes": 2, "threads": 1},
                    follow_redirects=True)
    assert r.status_code == 200 and b"5 topics" in r.data
    assert client.get("/topic/1").status_code == 200
    assert client.get("/topic/1?page=2").status_code == 200
    r = client.get("/search?q=Chelsea")
    assert b"results" in r.data and b"Chelsea" in r.data


def test_serial_from_web(client):
    upload(client, BBC)
    r = client.post("/run", data={"dataset_id": 1, "k": 4, "processes": 0, "threads": 1}, follow_redirects=True)
    assert b"4 topics" in r.data


def test_bad_inputs(client, tmp_path):
    bad = tmp_path / "bad.tsv"
    bad.write_text("hello\nworld\n")
    assert b"Could not load dataset" in upload(client, str(bad)).data
    r = client.post("/run", data={"dataset_id": 1, "k": "abc"}, follow_redirects=True)
    assert b"must be a whole number" in r.data
    r = client.post("/run", data={"dataset_id": 1, "k": 1000}, follow_redirects=True)
    assert b"between" in r.data
    assert client.get("/topic/999").status_code == 404
    assert client.post("/upload", data={}, follow_redirects=True).status_code == 200


def test_daily_digest_and_tracking(client, tmp_path):
    rows = []
    for day in ("2026-01-01", "2026-01-02", "2026-01-03"):
        for i in range(12):
            rows.append((f"{day}-c{i}", day, "sport", "Cricket news",
                         f"Pakistan cricket team won the test match against England in Lahore {i}. "
                         "The captain praised the bowlers after a long series."))
            rows.append((f"{day}-o{i}", day, "business", "Oil news",
                         f"Oil prices rose sharply as global markets worried about supply {i}. "
                         "Traders expect fuel prices to stay high this month."))
    path = write_tsv(str(tmp_path / "days.tsv"), rows)
    upload(client, path, name="days")
    r = client.post("/daily", data={"dataset_id": 1, "k": 2, "days": 3, "processes": 2},
                    follow_redirects=True)
    assert b"Daily digest ready for 3 days" in r.data
    assert b"Continues from yesterday" in r.data
    import app as webapp
    with webapp.db.connect() as con:
        last = con.execute("SELECT id FROM topics ORDER BY id DESC LIMIT 1").fetchone()["id"]
    r = client.get(f"/topic/{last}")
    assert b"This story over days" in r.data
