"""Calibración con puntos + líneas y estimación de medidas reales del campo."""
import cv2
import numpy as np

from tactica.calibration import fit
from tactica.pitch import landmarks, project

TRUE_L, TRUE_W = 102.0, 64.0


def camera():
    # cámara baja en la banda de abajo mirando al centro-izquierda (como el vídeo de Getafe)
    pp = np.float32([[15, 0], [75, 0], [62, TRUE_W], [38, TRUE_W]])
    ii = np.float32([[0, 60], [1280, 70], [1180, 700], [300, 710]])
    return cv2.getPerspectiveTransform(pp, ii)  # campo → imagen


def click(Hp2i, pitch_pt, noise=1.5, rng=np.random.default_rng(0)):
    return (project(Hp2i, [pitch_pt])[0] + rng.normal(0, noise, 2)).tolist()


def test_points_and_lines_recover_dims():
    Hp2i = camera()
    lm = landmarks(TRUE_L, TRUE_W)
    items = [{"landmark": n, "img": click(Hp2i, lm[n])} for n in
             ("halfway_top", "center_spot", "circle_top", "circle_left", "left_arc_apex")]
    for x in (40, 46, 55, 60):  # banda cercana: no hay esquinas visibles, solo la línea
        items.append({"line": "touch_bottom", "img": click(Hp2i, (x, TRUE_W))})
    for y in (45, 55, 62):
        items.append({"line": "halfway", "img": click(Hp2i, (TRUE_L / 2, y))})
    for a in (2.0, 2.6, 3.4):
        items.append({"line": "circle", "img": click(Hp2i, (TRUE_L / 2 + 9.15 * np.cos(a), TRUE_W / 2 + 9.15 * np.sin(a)))})
    r = fit(items, 100.0, 59.0, estimate_dims=True)  # medidas equivocadas de partida
    assert abs(r["W"] - TRUE_W) < 2.0, r["W"]
    # un jugador junto a la banda cercana debe caer donde está de verdad
    truth = np.array([[50.0, TRUE_W - 2]])
    est = project(r["H"], project(Hp2i, truth))
    assert np.linalg.norm(est - truth) < 1.0, est
    assert r["error_m"] < 0.6


def test_without_lines_wrong_dims_is_worse():
    Hp2i = camera()
    lm = landmarks(TRUE_L, TRUE_W)
    items = [{"landmark": n, "img": click(Hp2i, lm[n])} for n in
             ("halfway_top", "center_spot", "circle_top", "circle_left", "left_arc_apex")]
    r = fit(items, 100.0, 59.0, estimate_dims=False)
    truth = np.array([[50.0, TRUE_W - 2]])
    est = project(r["H"], project(Hp2i, truth))
    assert np.linalg.norm(est - truth) > 2.0  # sin líneas cercanas y con medidas malas, falla (por eso las líneas)
