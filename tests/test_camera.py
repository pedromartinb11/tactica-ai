"""Cámara fija que gira en la grada: estimación de su posición, encaje de homografías y propuesta automática."""
import os
import tempfile

import cv2
import numpy as np
import pytest

os.environ.setdefault("TACTICA_DATA", tempfile.mkdtemp())
os.environ["TACTICA_EMBEDDED_WORKER"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from tactica import api  # noqa: E402
from tactica.camera import Camera, compose, decompose, visible_grid  # noqa: E402
from tactica.pitch import pitch_polylines  # noqa: E402

L, W = 102.0, 64.0
C_TRUE = np.array([51.0, W + 16.0, -9.0])  # en la grada de la banda cercana, 9 m de altura


def look(target, f, w, h, C=C_TRUE):
    z = np.asarray(target, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, -1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rv, _ = cv2.Rodrigues(np.vstack([x, y, z]))
    return compose(rv.ravel(), f, C, w, h)


def reproj(H_est, H_true, w, h):
    P, uv = visible_grid(H_true, w, h, L, W)
    G = np.linalg.inv(H_est)
    hom = np.c_[P, np.ones(len(P))] @ G.T
    return float(np.median(np.linalg.norm(hom[:, :2] / hom[:, 2:] - uv, axis=1)))


def test_decompose_and_fit():
    w, h = 1920, 1080
    Hs = [look([tx, 30, 0], f, w, h) for tx, f in [(16, 1900), (51, 1500), (86, 1800)]]
    f, R, C = decompose(Hs[1], w, h, L, W)
    assert abs(f - 1500) < 1 and np.allclose(C, C_TRUE, atol=0.05)
    cam, info = Camera.fit(Hs, w, h, L, W)
    assert np.allclose(cam.C, C_TRUE, atol=0.1)
    assert info["plausible"] and info["consistent"] and abs(info["height_m"] - 9) < 0.2
    assert abs(info["dist_touchline_m"] - 16) < 0.2


def test_snap_removes_impossible_distortion():
    w, h = 1280, 720
    H = look([40, 32, 0], 1100, w, h)
    cam = Camera(C_TRUE, w, h, L, W)
    # una deriva típica de encadenar homografías: cizalla + perspectiva que ninguna cámara real produce
    D = np.array([[1, 0.03, 0], [0.01, 1, 0], [2e-5, 0, 1]])
    bad = H @ D
    assert reproj(cam.snap(bad), H, w, h) < reproj(bad, H, w, h)
    assert reproj(cam.snap(H), H, w, h) < 0.5  # una homografía buena no se estropea


def _render_pan_video(path, w=640, h=360, fps=25, secs=4):
    """Campo con césped texturizado y líneas blancas grabado por una cámara que gira de izquierda a derecha."""
    ppm = 8
    rng = np.random.default_rng(0)
    top = rng.integers(40, 140, (int((W + 20) * ppm), int((L + 20) * ppm)), dtype=np.uint8)
    top = cv2.GaussianBlur(top, (5, 5), 0)
    top = cv2.merge([top // 3, top, top // 3])
    S = np.array([[ppm, 0, 10 * ppm], [0, ppm, 10 * ppm], [0, 0, 1.0]])  # metros → píxeles de la vista cenital
    for ln in pitch_polylines(L, W):
        q = (np.c_[ln, np.ones(len(ln))] @ S.T)[:, :2].astype(np.int32)
        cv2.polylines(top, [q], False, (255, 255, 255), 2)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    truth = []
    n = fps * secs
    for i in range(n):
        tx = 30 + 40 * i / (n - 1)
        H = look([tx, 30, 0], 700, w, h)
        G = np.linalg.inv(H) @ np.linalg.inv(S)
        vw.write(cv2.warpPerspective(top, G, (w, h), borderMode=cv2.BORDER_CONSTANT))
        truth.append(H)
    vw.release()
    return truth


@pytest.fixture(scope="module")
def client():
    c = TestClient(api.app)
    r = c.post("/api/auth/register", json={"club": "CD Cam", "email": "cam@b.com", "password": "12345678"})
    c.headers["Authorization"] = "Bearer " + r.json()["token"]
    return c


def test_manual_mapping_and_propose(client):
    path = os.path.join(tempfile.mkdtemp(), "pan.mp4")
    truth = _render_pan_video(path)
    w, h = 640, 360
    with open(path, "rb") as f:
        m = client.post("/api/matches", data={"title": "Pan", "camera_mode": "moving", "pitch_length": L,
                                              "pitch_width": W}, files={"file": ("pan.mp4", f, "video/mp4")}).json()
    mid = m["id"]
    # mapeo «ajustado a mano» en el segundo 0 (el que dejaría el usuario arrastrando las líneas)
    r = client.post(f"/api/matches/{mid}/calibration", json={"t": 0, "points": [], "H": truth[0].tolist()})
    assert r.status_code == 200, r.text
    r = r.json()
    assert r["quality"] == "ajustada a mano" and r["lines"]
    assert r["camera"] is not None  # con un solo fotograma ya hay una primera estimación de la cámara
    # propuesta a los 3 s: la cámara ha girado ~30 m de campo
    p = client.get(f"/api/matches/{mid}/propose", params={"t": 3.0}).json()
    i = int(3.0 * 25)
    err = min(reproj(np.array(p["H"]), truth[j], w, h) for j in range(i - 1, i + 2))  # el salto de vídeo puede caer ±1 fotograma
    assert err < 6, (err, p["how"])
    # dos fotogramas guardados → la cámara se estima bien
    r = client.post(f"/api/matches/{mid}/calibration", json={"t": 3.0, "points": [], "H": truth[i].tolist()}).json()
    assert r["camera"]["plausible"] and abs(r["camera"]["height_m"] - 9) < 1.0
