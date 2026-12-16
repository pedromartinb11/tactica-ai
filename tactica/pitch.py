"""Geometría del campo, calibración (homografía) y compensación del movimiento de cámara.

Sistema de coordenadas del campo (metros):
    x ∈ [0, L] a lo largo (de la portería izquierda a la derecha según la cámara)
    y ∈ [0, W] a lo ancho (de la banda lejana a la banda cercana a la cámara)
"""
from __future__ import annotations

import cv2
import numpy as np

PENALTY_DEPTH = 16.5
PENALTY_WIDTH = 40.32
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_WIDTH = 18.32
PENALTY_SPOT = 11.0
CIRCLE_R = 9.15
GOAL_WIDTH = 7.32


def landmarks(L: float = 105.0, W: float = 68.0) -> dict[str, tuple[float, float]]:
    """Puntos reconocibles del campo que el usuario puede marcar en la imagen."""
    cy = W / 2
    pa = PENALTY_WIDTH / 2
    ga = GOAL_AREA_WIDTH / 2
    pts = {
        "corner_top_left": (0, 0), "corner_top_right": (L, 0),
        "corner_bottom_left": (0, W), "corner_bottom_right": (L, W),
        "halfway_top": (L / 2, 0), "halfway_bottom": (L / 2, W),
        "center_spot": (L / 2, cy),
        "circle_top": (L / 2, cy - CIRCLE_R), "circle_bottom": (L / 2, cy + CIRCLE_R),
        "circle_left": (L / 2 - CIRCLE_R, cy), "circle_right": (L / 2 + CIRCLE_R, cy),
    }
    d45 = CIRCLE_R * np.sqrt(0.5)
    pts.update({  # círculo central a 45°
        "circle_top_left": (L / 2 - d45, cy - d45), "circle_top_right": (L / 2 + d45, cy - d45),
        "circle_bottom_left": (L / 2 - d45, cy + d45), "circle_bottom_right": (L / 2 + d45, cy + d45),
    })
    arc_y = float(np.sqrt(CIRCLE_R ** 2 - (PENALTY_DEPTH - PENALTY_SPOT) ** 2))  # media luna ∩ línea del área
    for side, x0, sgn in (("left", 0.0, 1), ("right", L, -1)):
        pts.update({
            f"{side}_box_top_line": (x0, cy - pa), f"{side}_box_bottom_line": (x0, cy + pa),
            f"{side}_box_top_corner": (x0 + sgn * PENALTY_DEPTH, cy - pa),
            f"{side}_box_bottom_corner": (x0 + sgn * PENALTY_DEPTH, cy + pa),
            f"{side}_six_top_line": (x0, cy - ga), f"{side}_six_bottom_line": (x0, cy + ga),
            f"{side}_six_top_corner": (x0 + sgn * GOAL_AREA_DEPTH, cy - ga),
            f"{side}_six_bottom_corner": (x0 + sgn * GOAL_AREA_DEPTH, cy + ga),
            f"{side}_penalty_spot": (x0 + sgn * PENALTY_SPOT, cy),
            # media luna (semicírculo del área)
            f"{side}_arc_top": (x0 + sgn * PENALTY_DEPTH, cy - arc_y),
            f"{side}_arc_bottom": (x0 + sgn * PENALTY_DEPTH, cy + arc_y),
            f"{side}_arc_apex": (x0 + sgn * (PENALTY_SPOT + CIRCLE_R), cy),
            # palos (base)
            f"{side}_post_top": (x0, cy - GOAL_WIDTH / 2), f"{side}_post_bottom": (x0, cy + GOAL_WIDTH / 2),
        })
    return {k: (float(v[0]), float(v[1])) for k, v in pts.items()}


def pitch_polylines(L: float = 105.0, W: float = 68.0) -> list[np.ndarray]:
    """Todas las líneas del campo como polilíneas en metros (para dibujarlas sobre la imagen)."""
    cy = W / 2
    lines = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float),
             np.array([[L / 2, 0], [L / 2, W]], float)]
    a = np.linspace(0, 2 * np.pi, 73)
    lines.append(np.c_[L / 2 + CIRCLE_R * np.cos(a), cy + CIRCLE_R * np.sin(a)])
    for x0, s in ((0.0, 1), (L, -1)):
        for d, hw in ((PENALTY_DEPTH, PENALTY_WIDTH / 2), (GOAL_AREA_DEPTH, GOAL_AREA_WIDTH / 2)):
            lines.append(np.array([[x0, cy - hw], [x0 + s * d, cy - hw], [x0 + s * d, cy + hw], [x0, cy + hw]], float))
        ang = np.arccos((PENALTY_DEPTH - PENALTY_SPOT) / CIRCLE_R)
        t = np.linspace(-ang, ang, 25)
        lines.append(np.c_[x0 + s * (PENALTY_SPOT + CIRCLE_R * np.cos(t)), cy + CIRCLE_R * np.sin(t)])
    return lines


def project_polylines(H_img2pitch: np.ndarray, lines: list[np.ndarray], ref_pitch_pts=None) -> list[list]:
    """Proyecta polilíneas del campo a la imagen descartando lo que queda «detrás» de la cámara."""
    Hinv = np.linalg.inv(H_img2pitch)
    sign = 1.0
    if ref_pitch_pts is not None and len(ref_pitch_pts):
        w = np.c_[np.asarray(ref_pitch_pts, float), np.ones(len(ref_pitch_pts))] @ Hinv[2]
        sign = float(np.sign(np.median(w))) or 1.0
    out = []
    for ln in lines:
        hom = np.c_[ln, np.ones(len(ln))] @ Hinv.T
        ok = hom[:, 2] * sign > 1e-6
        seg = []
        for p, k in zip(hom, ok):
            if k:
                seg.append([round(float(p[0] / p[2]), 1), round(float(p[1] / p[2]), 1)])
            elif len(seg) > 1:
                out.append(seg); seg = []
            else:
                seg = []
        if len(seg) > 1:
            out.append(seg)
    return out


def homography_from_points(image_pts: list, pitch_pts: list) -> tuple[np.ndarray, float]:
    """Calcula la homografía imagen→campo. Devuelve (H, error medio en metros)."""
    src = np.asarray(image_pts, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(pitch_pts, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4:
        raise ValueError("Se necesitan al menos 4 puntos de calibración")
    if len(src) >= 5:
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 1.5)
    else:
        H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("Puntos de calibración degenerados (¿tres en línea?)")
    err = float(np.mean(np.linalg.norm(project(H, src) - dst, axis=1)))
    return H, err


def project(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)


def green_mask(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))


def rough_homography(frame_bgr: np.ndarray, L: float, W: float) -> np.ndarray:
    """Calibración aproximada sin intervención: estira la zona verde al rectángulo del campo.

    Solo vale para tener una idea con cámara táctica que ve todo el campo; los
    resultados se marcan como de baja calidad.
    """
    m = green_mask(frame_bgr)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = m.shape
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        quad = cv2.approxPolyDP(cv2.convexHull(c), 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(quad) == 4:
            # ordenar: arriba-izq, arriba-der, abajo-der, abajo-izq
            s = quad.sum(1); d = np.diff(quad, axis=1).ravel()
            src = np.array([quad[np.argmin(s)], quad[np.argmin(d)], quad[np.argmax(s)], quad[np.argmax(d)]], float)
        else:
            x, y, bw, bh = cv2.boundingRect(c)
            src = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], float)
    else:
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    dst = np.array([[0, 0], [L, 0], [L, W], [0, W]], float)
    H, _ = cv2.findHomography(src, dst, 0)
    return H


class CameraMotion:
    """Estima la homografía de cada fotograma respecto al fotograma de referencia calibrado.

    Una cámara que solo gira y hace zoom (trípode en la grada) relaciona dos
    fotogramas por una homografía exacta, así que encadenarlas es válido. Para
    limitar la deriva, se intenta re-anclar periódicamente contra la referencia.
    """

    def __init__(self, ref_frame: np.ndarray, work_width: int = 960, reanchor_every: int = 15):
        self.scale = work_width / ref_frame.shape[1]
        self.orb = cv2.ORB_create(2500, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ref_kp, self.ref_des = self._features(ref_frame, None)
        self.prev_kp, self.prev_des = self.ref_kp, self.ref_des
        self.H_prev_to_ref = np.eye(3)
        self.reanchor_every = reanchor_every
        self.n = 0
        self.failures = 0

    def _features(self, frame, boxes):
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        if boxes is not None:
            for x1, y1, x2, y2 in (np.asarray(boxes) * self.scale).astype(int):
                mask[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4] = 0  # los jugadores se mueven: fuera
        return self.orb.detectAndCompute(gray, mask)

    def _match(self, kp1, des1, kp2, des2):
        if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
            return None
        knn = self.matcher.knnMatch(des1, des2, k=2)
        good = [m for m_n in knn if len(m_n) == 2 for m, n in [m_n] if m.distance < 0.75 * n.distance]
        if len(good) < 12:
            return None
        a = np.float32([kp1[m.queryIdx].pt for m in good])
        b = np.float32([kp2[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
        if H is None or inl.sum() < 10:
            return None
        S = np.diag([self.scale, self.scale, 1.0])
        return np.linalg.inv(S) @ H @ S  # a coordenadas de imagen originales

    def update(self, frame: np.ndarray, boxes=None) -> np.ndarray:
        """Devuelve H (fotograma actual → fotograma de referencia)."""
        self.n += 1
        kp, des = self._features(frame, boxes)
        H = None
        if self.n % self.reanchor_every == 0:
            H = self._match(kp, des, self.ref_kp, self.ref_des)
        if H is None:
            H_cur_prev = self._match(kp, des, self.prev_kp, self.prev_des)
            if H_cur_prev is not None:
                H = self.H_prev_to_ref @ H_cur_prev
        if H is None:
            self.failures += 1
            H = self.H_prev_to_ref  # se asume cámara quieta en este paso
        else:
            H = H / H[2, 2]
        self.H_prev_to_ref = H
        self.prev_kp, self.prev_des = kp, des
        return H
