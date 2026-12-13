"""Detector de jugadores, porteros, árbitros y balón (YOLO / Ultralytics).

Admite dos tipos de pesos:
  * Modelo específico de fútbol (recomendado) con clases como
    ``ball, goalkeeper, player, referee`` — ver ``scripts/train_detector.py``.
  * Modelo COCO genérico (``yolo11n.pt``, ``yolo11m.pt``…): usa ``person`` y ``sports ball``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROLE_PLAYER, ROLE_GK, ROLE_REF = "player", "goalkeeper", "referee"


@dataclass
class Detections:
    boxes: np.ndarray        # (N,4) xyxy de personas
    conf: np.ndarray         # (N,)
    roles: list[str]         # player/goalkeeper/referee ("player" si el modelo no distingue)
    ball: np.ndarray | None  # (M,5) xyxy+conf de candidatos a balón


class Detector:
    def __init__(self, weights: str, device: str, imgsz: int, conf_player: float, conf_ball: float,
                 ball_weights: str | None = None, ball_tiles: bool = False):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.ball_model = YOLO(ball_weights) if ball_weights else None
        self.device, self.imgsz = device, imgsz
        self.conf_player, self.conf_ball = conf_player, conf_ball
        self.ball_tiles = ball_tiles
        self.tile_imgsz = 960
        names = {i: n.lower() for i, n in self.model.names.items()}
        self.football = any(n in ("player", "goalkeeper", "referee") for n in names.values())
        if self.football:
            self.person_cls = {i: n for i, n in names.items() if n in ("player", "goalkeeper", "referee")}
            self.ball_cls = [i for i, n in names.items() if n in ("ball", "football", "sports ball")]
        else:
            self.person_cls = {i: "player" for i, n in names.items() if n == "person"}
            self.ball_cls = [i for i, n in names.items() if n == "sports ball"]

    def _run(self, model, img, classes, conf, imgsz):
        r = model.predict(img, imgsz=imgsz, conf=conf, classes=classes, device=self.device, verbose=False)[0]
        b = r.boxes
        return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)

    def _ball_tiled(self, frame):
        """Busca el balón en 2×2 teselas solapadas (en un solo lote en GPU): el balón ocupa pocos píxeles."""
        h, w = frame.shape[:2]
        th, tw = int(h * 0.6), int(w * 0.6)
        model = self.ball_model or self.model
        cls = None if self.ball_model else self.ball_cls
        offs = [(oy, ox) for oy in (0, h - th) for ox in (0, w - tw)]
        tiles = [frame[oy:oy + th, ox:ox + tw] for oy, ox in offs]
        res = model.predict(tiles, imgsz=self.tile_imgsz, conf=self.conf_ball, classes=cls,
                            device=self.device, verbose=False)
        out = []
        for (oy, ox), r in zip(offs, res):
            for bb, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                out.append([bb[0] + ox, bb[1] + oy, bb[2] + ox, bb[3] + oy, c])
        return np.array(out) if out else None

    def __call__(self, frame: np.ndarray) -> Detections:
        classes = list(self.person_cls) + ([] if self.ball_model else self.ball_cls)
        xyxy, conf, cls = self._run(self.model, frame, classes, min(0.1, self.conf_ball), self.imgsz)
        is_person = np.isin(cls, list(self.person_cls))  # baja confianza incluida: la usa el tracker
        boxes, pconf = xyxy[is_person], conf[is_person]
        roles = [self.person_cls[c] for c in cls[is_person]]

        if self.ball_tiles:
            ball = self._ball_tiled(frame)
        elif self.ball_model:
            bx, bc, _ = self._run(self.ball_model, frame, None, self.conf_ball, self.imgsz)
            ball = np.c_[bx, bc] if len(bx) else None
        else:
            m = np.isin(cls, self.ball_cls) & (conf >= self.conf_ball)
            ball = np.c_[xyxy[m], conf[m]] if m.any() else None
        if ball is not None and len(ball):
            # descartar "balones" enormes (cabezas, conos lejanos…): un balón es pequeño respecto a un jugador
            ref_h = np.median(boxes[:, 3] - boxes[:, 1]) if len(boxes) else frame.shape[0] * 0.1
            size = np.maximum(ball[:, 2] - ball[:, 0], ball[:, 3] - ball[:, 1])
            ball = ball[size < 0.6 * ref_h]
            if not len(ball):
                ball = None
        return Detections(boxes, pconf, roles, ball)
