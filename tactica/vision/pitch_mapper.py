"""Mapeo automático del campo fotograma a fotograma.

Combina dos fuentes:
  1. Un modelo de puntos clave del campo (YOLO-pose, 32 puntos: esquinas, áreas, medio
     campo, círculo central…) que reconoce las líneas en cada fotograma y da una
     homografía absoluta imagen→campo. Es lo que hace que la cámara pueda moverse,
     hacer zoom o cambiar de campo sin perder la referencia.
  2. El movimiento de cámara entre fotogramas (ORB + homografía), que cubre los
     fotogramas donde se ven pocas líneas (zona central del campo, oclusiones).

Las dos estimaciones se fusionan en el espacio de imagen para que el mapeo sea
estable (sin saltos) y no acumule deriva.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from ..pitch import CIRCLE_R, GOAL_AREA_DEPTH, GOAL_AREA_WIDTH, PENALTY_DEPTH, PENALTY_SPOT, PENALTY_WIDTH, project


def layout32(L: float, W: float) -> np.ndarray:
    """Los 32 puntos del campo en el orden del dataset de Roboflow «football-field-detection»
    (mismo orden que `sports.configs.soccer.SoccerPitchConfiguration`), en metros.

    Las áreas tienen medidas reglamentarias fijas; largo y ancho son los del campo real.
    """
    pw, pl = PENALTY_WIDTH, PENALTY_DEPTH
    gw, gl = GOAL_AREA_WIDTH, GOAL_AREA_DEPTH
    c, r, ps = W / 2, CIRCLE_R, PENALTY_SPOT
    return np.array([
        (0, 0), (0, c - pw / 2), (0, c - gw / 2), (0, c + gw / 2), (0, c + pw / 2), (0, W),
        (gl, c - gw / 2), (gl, c + gw / 2), (ps, c),
        (pl, c - pw / 2), (pl, c - gw / 2), (pl, c + gw / 2), (pl, c + pw / 2),
        (L / 2, 0), (L / 2, c - r), (L / 2, c + r), (L / 2, W),
        (L - pl, c - pw / 2), (L - pl, c - gw / 2), (L - pl, c + gw / 2), (L - pl, c + pw / 2),
        (L - ps, c), (L - gl, c - gw / 2), (L - gl, c + gw / 2),
        (L, 0), (L, c - pw / 2), (L, c - gw / 2), (L, c + gw / 2), (L, c + pw / 2), (L, W),
        (L / 2 - r, c), (L / 2 + r, c),
    ], dtype=np.float64)


def white_lines_only(frame: np.ndarray) -> np.ndarray:
    """Borra las líneas de colores (fútbol 7, otros deportes) pintándolas del color del césped.

    El modelo del campo solo debe ver las líneas BLANCAS del fútbol 11. Una línea de color
    tiene saturación alta y un tono que no es verde; una blanca tiene saturación baja.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s_, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = (h >= 30) & (h <= 90) & (s_ > 40)
    coloured = (s_ > 70) & (v > 90) & ~grass
    if not coloured.any():
        return frame
    # solo dentro del césped (no tocar gradas, cielo ni equipaciones fuera del campo)
    field = cv2.dilate(cv2.morphologyEx(grass.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)),
                       np.ones((9, 9), np.uint8)).astype(bool)
    mask = coloured & field
    if not mask.any():
        return frame
    out = frame.copy()
    grass_bgr = np.median(frame[grass], axis=0) if grass.any() else np.array([60, 120, 60])
    out[cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)] = grass_bgr.astype(np.uint8)
    return out


class KeypointModel:
    """Envoltorio del modelo YOLO-pose de puntos del campo."""

    def __init__(self, weights: str, device: str = "cpu", imgsz: int = 640, only_white: bool = True):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device, self.imgsz, self.only_white = device, imgsz, only_white

    def __call__(self, frame: np.ndarray):
        if self.only_white:
            frame = white_lines_only(frame)
        r = self.model.predict(frame, imgsz=self.imgsz, conf=0.25, device=self.device, verbose=False)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return None
        i = int(r.boxes.conf.argmax())
        xy = r.keypoints.xy[i].cpu().numpy().astype(np.float64)
        conf = r.keypoints.conf[i].cpu().numpy() if r.keypoints.conf is not None else np.ones(len(xy))
        return xy, conf

    def correspondences(self, frame: np.ndarray, L: float, W: float, min_conf: float = 0.5):
        out = self(frame)
        if out is None:
            return np.zeros((0, 2)), np.zeros((0, 2))
        xy, conf = out
        h, w = frame.shape[:2]
        ok = (conf >= min_conf) & (xy[:, 0] > 1) & (xy[:, 1] > 1) & (xy[:, 0] < w - 1) & (xy[:, 1] < h - 1)
        return xy[ok], layout32(L, W)[ok]


def make_pitch_model(vision_cfg):
    """El mejor reconocedor de campo disponible: PnLCalib (57 puntos + 23 líneas) o YOLO-pose (32 puntos)."""
    pnl_dir = os.environ.get("TACTICA_PNL_DIR")
    if pnl_dir and os.path.exists(os.path.join(pnl_dir, "SV_kp")):
        from .pnl_backend import PnLModel
        return PnLModel(os.path.join(pnl_dir, "repo"), os.path.join(pnl_dir, "SV_kp"),
                        os.path.join(pnl_dir, "SV_lines"), vision_cfg.device)
    if vision_cfg.pitch_weights:
        return KeypointModel(vision_cfg.pitch_weights, vision_cfg.device)
    return None


def homography_from_correspondences(src, dst, img_shape, L, W, min_points=6):
    """Homografía imagen→campo robusta. None si no es fiable.

    Comprobaciones (inspiradas en pitch-replay): puntos suficientes y repartidos, RANSAC,
    error de reproyección, sin reflejo, y todo el césped visible por delante del horizonte.
    """
    if src is None or len(src) < min_points:
        return None
    hull = cv2.convexHull(np.asarray(dst, np.float32))
    if cv2.contourArea(hull) < 60.0:
        return None
    H, inl = cv2.findHomography(np.asarray(src, float), np.asarray(dst, float), cv2.RANSAC, 1.5)
    if H is None or inl is None or inl.sum() < min_points:
        return None
    inl = inl.ravel().astype(bool)
    if inl.sum() >= 5 and inl.mean() < 0.6:
        return None  # demasiados puntos que no cuadran: detección poco fiable
    err = float(np.mean(np.linalg.norm(project(H, src[inl]) - dst[inl], axis=1)))
    if err > 2.0:
        return None
    h, w = img_shape[:2]
    corners = np.array([[0, h * 0.35], [w, h * 0.35], [w, h], [0, h]], float)
    den = np.c_[corners, np.ones(4)] @ H[2]
    if not ((den > 0).all() or (den < 0).all()):
        return None  # el horizonte cruza la zona de césped: homografía degenerada
    if np.linalg.det(H[:2, :2]) * np.sign(den[0]) == 0:
        return None
    probe = project(H, [[w / 2, h * 0.9]])[0]
    if not (-25 < probe[0] < L + 25 and -25 < probe[1] < W + 25):
        return None
    return H, int(inl.sum()), err


def homography_from_keypoints(xy, conf, layout, img_shape, min_conf=0.5, min_points=6):
    """Homografía imagen→campo a partir de los 32 puntos YOLO-pose. None si no es fiable."""
    if xy is None:
        return None
    h, w = img_shape[:2]
    ok = (conf >= min_conf) & (xy[:, 0] > 1) & (xy[:, 1] > 1) & (xy[:, 0] < w - 1) & (xy[:, 1] < h - 1)
    return homography_from_correspondences(xy[ok], layout[ok], img_shape, layout[:, 0].max(), layout[:, 1].max(),
                                           min_points)


class _Motion:
    """Homografía entre el fotograma actual y el anterior (cámara que gira / hace zoom)."""

    def __init__(self, work_width: int = 960):
        self.work_width = work_width
        self.orb = cv2.ORB_create(2500, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.prev = None

    def features(self, frame, boxes):
        s = self.work_width / frame.shape[1]
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        if boxes is not None:
            for x1, y1, x2, y2 in (np.asarray(boxes).reshape(-1, 4) * s).astype(int):
                mask[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4] = 0
        kp, des = self.orb.detectAndCompute(gray, mask)
        return kp, des, s

    def match(self, a, b):
        """H que lleva coordenadas de imagen de `a` a las de `b` (o None)."""
        return self.match_n(a, b)[0]

    def match_n(self, a, b):
        """(H, nº de coincidencias buenas) o (None, 0)."""
        kp1, des1, s = a
        kp2, des2, _ = b
        if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
            return None, 0
        good = []
        for m_n in self.matcher.knnMatch(des1, des2, k=2):
            if len(m_n) == 2 and m_n[0].distance < 0.75 * m_n[1].distance:
                good.append(m_n[0])
        if len(good) < 12:
            return None, 0
        p1 = np.float32([kp1[m.queryIdx].pt for m in good])
        p2 = np.float32([kp2[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
        if H is None or inl.sum() < 10:
            return None, 0
        S = np.diag([s, s, 1.0])
        return np.linalg.inv(S) @ H @ S, int(inl.sum())

    def step(self, frame, boxes):
        f = self.features(frame, boxes)
        H = self.match(f, self.prev) if self.prev is not None else None
        self.prev = f
        return H, f


class PitchMapper:
    """Devuelve, para cada fotograma, la homografía imagen→campo y de dónde ha salido."""

    def __init__(self, L: float, W: float, keypoint_model=None, anchor: tuple | None = None,
                 use_motion: bool = True, kp_every: int = 1, blend: float = 0.65, anchors: list | None = None,
                 camera=None):
        self.L, self.W = L, W
        self.layout = layout32(L, W)
        self.kp = keypoint_model
        self.use_motion = use_motion
        self.kp_every = max(1, kp_every)
        self.blend = blend
        self.motion = _Motion() if use_motion else None
        self.H = None  # imagen(prev)→campo
        self.anchors = []  # [(features, H)] fotogramas calibrados a mano
        self.n = 0
        self.stats = {"keypoints": 0, "motion": 0, "fused": 0, "anchor": 0, "hold": 0, "none": 0}
        self.kp_errors = []
        # cámara fija en la grada: toda H debe ser un giro/zoom de la misma cámara (evita deformaciones)
        self.camera = camera
        self.stats["snapped"] = 0
        refs = list(anchors or []) + ([anchor] if anchor is not None else [])
        if refs and not self.motion:
            self.motion = _Motion()
        for ref_frame, H_ref in refs:
            self.anchors.append((self.motion.features(ref_frame, None), H_ref))
        if self.anchors:
            self.H = self.anchors[0][1]
            self.motion.prev = self.anchors[0][0]

    def _best_anchor(self, feats):
        """Re-engancha con el fotograma calibrado que más se parece al actual (sin deriva)."""
        best, best_n = None, 0
        for a_feats, H_a in self.anchors:
            H_rel, n = self.motion.match_n(feats, a_feats)
            if H_rel is not None and n > best_n:
                best, best_n = H_a @ H_rel, n
        return best if best_n >= 25 else None

    def _fuse(self, H_kp, H_mot):
        """Mezcla dos homografías en el espacio de imagen alrededor de la zona visible."""
        try:
            Hinv_m = np.linalg.inv(H_mot)
            Hinv_k = np.linalg.inv(H_kp)
        except np.linalg.LinAlgError:
            return H_kp
        # zona del campo que ve la cámara: alrededor de donde apunta según los puntos clave
        centre = self._view_centre(H_kp)
        x0, y0 = np.clip(centre, [10, 10], [self.L - 10, self.W - 10])
        pts = np.array([[x0 - 10, y0 - 10], [x0 + 10, y0 - 10], [x0 + 10, y0 + 10], [x0 - 10, y0 + 10]])
        ik, im = project(Hinv_k, pts), project(Hinv_m, pts)
        if not (np.isfinite(ik).all() and np.isfinite(im).all()):
            return H_kp
        # si discrepan mucho, la cadena de movimiento se ha desviado: manda el modelo
        if np.median(np.linalg.norm(ik - im, axis=1)) > 60:
            return H_kp
        img = self.blend * ik + (1 - self.blend) * im
        return cv2.getPerspectiveTransform(img.astype(np.float32), pts.astype(np.float32))

    def _view_centre(self, H):
        return project(H, [[self._w / 2, self._h * 0.7]])[0]

    def update(self, frame: np.ndarray, boxes=None):
        self._h, self._w = frame.shape[:2]
        self.n += 1
        H_mot, feats = (None, None)
        if self.motion:
            H_cur_prev, feats = self.motion.step(frame, boxes)
            if H_cur_prev is not None and self.H is not None:
                H_mot = self.H @ H_cur_prev
            # re-anclar a los fotogramas calibrados a mano (cada 10 pasos, o si se perdió la cadena)
            if self.anchors and (self.n % 10 == 0 or H_mot is None):
                H_a = self._best_anchor(feats)
                if H_a is not None:
                    H_mot = H_a
                    self.stats["anchor"] += 1
        H_kp = None
        if self.kp is not None and (self.n % self.kp_every == 0 or H_mot is None):
            if hasattr(self.kp, "correspondences"):
                src, dst = self.kp.correspondences(frame, self.L, self.W)
                res = homography_from_correspondences(src, dst, frame.shape, self.L, self.W)
            else:  # función simple (tests): devuelve (xy, conf) de los 32 puntos
                out = self.kp(frame)
                res = homography_from_keypoints(out[0], out[1], self.layout, frame.shape) if out is not None else None
            if res is not None:
                H_kp = res[0]
                self.kp_errors.append(res[2])
        if H_kp is not None and H_mot is not None:
            H, src = self._fuse(H_kp, H_mot), "fused"
        elif H_kp is not None:
            H, src = H_kp, "keypoints"
        elif H_mot is not None:
            H, src = H_mot, "motion"
        elif self.H is not None:
            H, src = self.H, "hold"
        else:
            self.stats["none"] += 1
            return None, "none"
        H = H / H[2, 2]
        if self.camera is not None and src in ("motion", "fused"):
            sx = self._w / self.camera.w
            if abs(sx - 1) < 0.02 or abs(self._h / self.camera.h - sx) < 0.02:
                H = self.camera.snap(H, sx)
                self.stats["snapped"] += 1
        self.H = H
        self.stats[src] += 1
        return H, src

    def summary(self) -> dict:
        n = max(1, sum(v for k, v in self.stats.items() if k != "snapped"))
        out = {k: round(v / n, 3) for k, v in self.stats.items()}
        out["kp_error_m"] = round(float(np.median(self.kp_errors)), 2) if self.kp_errors else None
        return out
