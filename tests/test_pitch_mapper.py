"""Mapeo automático del campo con una cámara virtual que gira y hace zoom.

Se dibuja un campo sintético visto por una cámara en perspectiva que barre de una
portería a otra; un modelo de puntos clave simulado "ve" solo los puntos que caen en
imagen, y a ratos falla (como el real en el centro del campo). El mapeo debe
seguir dando posiciones correctas en metros.
"""
import cv2
import numpy as np

from tactica.pitch import project
from tactica.vision.pitch_mapper import PitchMapper, homography_from_keypoints, layout32

L, W = 100.0, 59.0
IMG_W, IMG_H = 1280, 720


def camera_H(pan: float, zoom: float) -> np.ndarray:
    """Homografía campo→imagen de una cámara en la grada que mira al punto (pan, W/2)."""
    span_x = 45 / zoom
    far, near = W + 2, -6
    # trapecio: la banda lejana se ve más estrecha (perspectiva)
    pts_pitch = np.float32([[pan - span_x * 0.8, far], [pan + span_x * 0.8, far],
                            [pan + span_x * 1.4, near], [pan - span_x * 1.4, near]])
    # la banda cercana (y pequeña) abajo de la imagen
    pts_img = np.float32([[0, 120], [IMG_W, 120], [IMG_W, IMG_H + 300], [0, IMG_H + 300]])
    pts_pitch[:, 1] = W - pts_pitch[:, 1]  # y=0 banda lejana arriba
    return cv2.getPerspectiveTransform(pts_pitch, pts_img)


def render(H_p2i, rng_tex):
    img = np.zeros((IMG_H, IMG_W, 3), np.uint8)
    img[:] = (40, 110, 50)
    # textura fija del "mundo" (grada y publicidad) para el seguimiento de cámara
    world = cv2.warpPerspective(rng_tex, H_p2i, (IMG_W, IMG_H))
    m = world.sum(2) > 0
    img[m] = world[m]
    lay = layout32(L, W)
    lines = [(0, 5), (24, 29), (0, 24), (5, 29), (13, 16), (9, 12), (1, 9), (4, 12), (17, 20), (25, 17), (28, 20),
             (6, 7), (2, 6), (3, 7), (22, 23), (26, 22), (27, 23)]
    for a, b in lines:
        p = project(H_p2i, [lay[a], lay[b]]).astype(int)
        cv2.line(img, tuple(p[0]), tuple(p[1]), (235, 235, 235), 3, cv2.LINE_AA)
    return img


def world_texture():
    rng = np.random.default_rng(1)
    # "grada" detrás de la banda lejana (y negativa en el campo) → zona con textura
    tex = np.zeros((IMG_H, IMG_W, 3), np.uint8)
    return tex, rng


def make_texture_on_pitch():
    """Textura en coordenadas de campo: anuncios y grada más allá de la banda lejana."""
    rng = np.random.default_rng(2)
    scale = 10  # px por metro
    tex = np.zeros((int((W + 20) * scale), int((L + 40) * scale), 3), np.uint8)
    for _ in range(900):
        x, y = rng.integers(0, tex.shape[1]), rng.integers(0, int(12 * scale))
        cv2.rectangle(tex, (x, y), (x + rng.integers(5, 40), y + rng.integers(5, 30)),
                      tuple(int(c) for c in rng.integers(30, 255, 3)), -1)
    # M = campo(m) → textura(px), con offset: textura empieza en x=-20 m, y=-12 m
    M = np.array([[scale, 0, 20 * scale], [0, scale, 12 * scale], [0, 0, 1]], float)
    return tex, M


def test_layout_has_32_points():
    lay = layout32(L, W)
    assert lay.shape == (32, 2)
    assert lay[:, 0].max() == L and lay[:, 1].max() == W


def test_keypoint_homography_recovers_truth():
    H_p2i = camera_H(80, 1.5)
    lay = layout32(L, W)
    xy = project(H_p2i, lay)
    res = homography_from_keypoints(xy, np.ones(32), lay, (IMG_H, IMG_W))
    assert res is not None
    H = res[0]
    probe = project(np.linalg.inv(H_p2i), [[640, 500]])
    assert np.allclose(project(H, project(H_p2i, probe)), probe, atol=0.05)


def test_mapper_tracks_moving_camera():
    tex, M = make_texture_on_pitch()
    lay = layout32(L, W)
    rng = np.random.default_rng(0)
    state = {}

    def fake_kp(frame):
        H_p2i = state["H"]
        if state["blind"]:
            return None  # el modelo no reconoce el campo en este fotograma
        xy = project(H_p2i, lay) + rng.normal(0, 1.5, (32, 2))
        inside = (xy[:, 0] > 0) & (xy[:, 0] < IMG_W) & (xy[:, 1] > 0) & (xy[:, 1] < IMG_H)
        conf = np.where(inside, 0.9, 0.1)
        return xy, conf

    mapper = PitchMapper(L, W, fake_kp)
    errors, sources = [], []
    pans = np.r_[np.linspace(15, 85, 50), np.linspace(85, 30, 30)]
    for k, pan in enumerate(pans):
        zoom = 1.3 + 0.3 * np.sin(k / 10)
        H_p2i = camera_H(pan, zoom)
        state["H"] = H_p2i
        state["blind"] = 25 <= k < 40  # zona central: sin puntos clave → movimiento de cámara
        world = cv2.warpPerspective(tex, H_p2i @ np.linalg.inv(M), (IMG_W, IMG_H))
        frame = render(H_p2i, tex)
        mask = world.sum(2) > 0
        frame[mask] = world[mask]
        H, src = mapper.update(frame)
        sources.append(src)
        # error en un punto del césped visible
        truth = np.array([[pan, W / 2]])
        img_pt = project(H_p2i, truth)
        est = project(H, img_pt)
        errors.append(float(np.linalg.norm(est - truth)))
    errors = np.array(errors)
    assert np.median(errors) < 0.6, errors
    assert errors.max() < 3.0, (errors.max(), sources[int(errors.argmax())])
    assert "motion" in sources and ("keypoints" in sources or "fused" in sources)


def test_mapper_with_manual_keyframes_only():
    """Cámara que gira desde la grada, sin modelo automático: 3 fotogramas calibrados a mano."""
    tex, M = make_texture_on_pitch()

    def frame_for(H_p2i):
        world = cv2.warpPerspective(tex, H_p2i @ np.linalg.inv(M), (IMG_W, IMG_H))
        f = render(H_p2i, tex)
        m = world.sum(2) > 0
        f[m] = world[m]
        return f

    anchors = []
    for pan in (20, 50, 80):
        H_p2i = camera_H(pan, 1.4)
        anchors.append((frame_for(H_p2i), np.linalg.inv(H_p2i)))
    mapper = PitchMapper(L, W, None, anchors=anchors)
    errors = []
    for k, pan in enumerate(np.r_[np.linspace(15, 85, 60), np.linspace(85, 40, 30)]):
        H_p2i = camera_H(pan, 1.3 + 0.2 * np.sin(k / 9))
        H, src = mapper.update(frame_for(H_p2i))
        truth = np.array([[pan, W / 2]])
        errors.append(float(np.linalg.norm(project(H, project(H_p2i, truth)) - truth)))
    errors = np.array(errors)
    assert np.median(errors) < 0.5, errors
    assert errors.max() < 2.5, errors.max()
    assert mapper.stats["anchor"] > 0
