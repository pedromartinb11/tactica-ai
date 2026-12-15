"""Flujo completo por la API: registro, subida, calibración, análisis, edición y clips."""
import os
import tempfile

import cv2
import numpy as np
import pytest

os.environ["TACTICA_DATA"] = tempfile.mkdtemp()
os.environ["TACTICA_EMBEDDED_WORKER"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from tactica import api, worker  # noqa: E402


@pytest.fixture(scope="module")
def client():
    c = TestClient(api.app)
    r = c.post("/api/auth/register", json={"club": "CD Test", "email": "a@b.com", "password": "12345678"})
    c.headers["Authorization"] = "Bearer " + r.json()["token"]
    return c


@pytest.fixture(scope="module")
def video():
    import ultralytics
    img = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg"))
    h, w = img.shape[:2]
    path = os.path.join(tempfile.mkdtemp(), "partido.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    for i in range(50):
        vw.write(cv2.warpAffine(img, np.float32([[1, 0, i * 0.4], [0, 1, 0]]), (w, h), borderMode=cv2.BORDER_REFLECT))
    vw.release()
    return path, w, h


def test_auth_required():
    assert TestClient(api.app).get("/api/matches").status_code == 401


def test_demo(client):
    m = client.post("/api/matches/demo").json()
    r = client.get(f"/api/matches/{m['id']}/result").json()
    assert r["stats"]["0"]["shots"] > 0 and r["insights"]
    tr = client.get(f"/api/matches/{m['id']}/tracking", params={"t0": 0, "t1": 5}).json()
    assert len(tr) > 10


def test_full_pipeline(client, video):
    path, w, h = video
    with open(path, "rb") as f:
        m = client.post("/api/matches", data={"title": "Test", "camera_mode": "moving"},
                        files={"file": ("partido.mp4", f, "video/mp4")}).json()
    mid = m["id"]
    assert client.get(f"/api/matches/{mid}/frame", params={"t": 1}).headers["content-type"] == "image/jpeg"
    pts = [{"img": [0, 0], "landmark": "corner_top_left"}, {"img": [w, 0], "landmark": "corner_top_right"},
           {"img": [w, h], "landmark": "corner_bottom_right"}, {"img": [0, h], "landmark": "corner_bottom_left"}]
    cal = client.post(f"/api/matches/{mid}/calibration", json={"t": 0, "points": pts}).json()
    assert cal["error_m"] < 0.01
    assert client.post(f"/api/matches/{mid}/start", json={"analysis_fps": 5}).status_code == 200
    assert worker.run_once()
    m = client.get(f"/api/matches/{mid}").json()
    assert m["status"] == "done", m["message"]
    r = client.get(f"/api/matches/{mid}/result").json()
    assert r["quality"]["avg_players_tracked"] >= 3
    # edición manual
    e = client.post(f"/api/matches/{mid}/events", json={"type": "goal", "team": 0, "t": 1.0}).json()
    r = client.get(f"/api/matches/{mid}/result").json()
    assert r["stats"]["0"]["goals_manual"] == 1
    assert client.delete(f"/api/matches/{mid}/events/{e['id']}").status_code == 200
    # vídeo con rangos (para poder saltar en el navegador) y clips
    v = client.get(f"/api/matches/{mid}/video", headers={"Range": "bytes=0-99"})
    assert v.status_code == 206 and len(v.content) == 100
    c = client.get(f"/api/matches/{mid}/clip", params={"start": 0.2, "end": 1.2})
    assert c.status_code == 200 and len(c.content) > 1000
    reel = client.post(f"/api/matches/{mid}/reel", json={"title": "test", "clips": [[0, 0.8, "A"], [1, 1.8, "B"]]})
    assert reel.status_code == 200 and len(reel.content) > 1000


def test_other_club_cannot_see(client):
    c2 = TestClient(api.app)
    tok = c2.post("/api/auth/register", json={"club": "Otro", "email": "x@y.com", "password": "12345678"}).json()["token"]
    c2.headers["Authorization"] = "Bearer " + tok
    assert c2.get("/api/matches").json() == []
    assert c2.get("/api/matches/1").status_code == 404


def test_import_without_copy(client, video, tmp_path, monkeypatch):
    import shutil
    path, w, h = video
    shutil.copy(path, tmp_path / "partido grande.mp4")
    monkeypatch.setattr(api, "IMPORT_DIR", str(tmp_path))
    files = client.get("/api/imports").json()["files"]
    assert files[0]["name"] == "partido grande.mp4"
    m = client.post("/api/matches/import", json={"filename": "partido grande.mp4", "title": "J5", "pitch_length": 100,
                                                 "pitch_width": 59}).json()
    assert client.get(f"/api/matches/{m['id']}/frame", params={"t": 1}).status_code == 200
    assert not any(p.suffix == ".mp4" for p in (api.db.match_dir(m["id"])).iterdir())  # no se ha copiado
    assert client.post("/api/matches/import", json={"filename": "../x.mp4", "title": "x"}).status_code == 400
    client.delete(f"/api/matches/{m['id']}")
    assert (tmp_path / "partido grande.mp4").exists()  # borrar el partido no borra el vídeo original


def test_resume_from_checkpoints(video, tmp_path):
    """Si la sesión se corta, los bloques ya analizados no se repiten."""
    import time as _t
    from tactica.config import AnalysisConfig
    from tactica.vision.tracking import run_tracking
    path, w, h = video
    cfg = AnalysisConfig()
    cfg.vision.analysis_fps = 5
    cal = {"t": 0, "image_points": [[0, 0], [w, 0], [w, h], [0, h]], "pitch_points": [[0, 0], [105, 0], [105, 68], [0, 68]]}
    a = run_tracking(path, cfg, cal, checkpoint_dir=str(tmp_path), chunk_s=0.8)
    assert len(list(tmp_path.glob("bloque_*.json.gz"))) >= 2
    t0 = _t.time()
    b = run_tracking(path, AnalysisConfig(vision=cfg.vision), cal, checkpoint_dir=str(tmp_path), chunk_s=0.8)
    assert [f["t"] for f in a["frames"]] == [f["t"] for f in b["frames"]]
    assert sum(len(f["p"]) for f in a["frames"]) == sum(len(f["p"]) for f in b["frames"])


def test_live_pipeline(client, video, monkeypatch):
    """Directo simulado con un fichero: se analiza, se publica y se para."""
    import threading
    from tactica import db, live
    path, w, h = video
    m = client.post("/api/matches/live", json={"title": "Directo", "url": "https://example.com/x.m3u8"}).json()
    mid = m["id"]
    monkeypatch.setattr(live, "resolve_stream", lambda u: path)
    assert db.claim_next_job() == mid
    th = threading.Thread(target=live.run_live, args=(mid, 1.0))
    th.start()
    th.join(timeout=240)
    assert not th.is_alive()
    m = client.get(f"/api/matches/{mid}").json()
    assert m["status"] == "done", m["message"]
    r = client.get(f"/api/matches/{mid}/result").json()
    assert r["meta"]["frames"] > 0  # sin modelo del campo no hay posiciones fiables, pero el flujo funciona
