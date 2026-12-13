"""Tracker multi-objeto estilo ByteTrack (asociación en dos etapas por IoU + velocidad constante).

Implementación propia y sin dependencias externas para no depender de cambios de API
de librerías de terceros.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


class _Track:
    __slots__ = ("id", "box", "vel", "cls", "hits", "lost")

    def __init__(self, tid, box, cls):
        self.id, self.box, self.vel, self.cls = tid, box.astype(float), np.zeros(4), cls
        self.hits, self.lost = 1, 0

    def predict(self):
        return self.box + self.vel

    def update(self, box, cls):
        self.vel = 0.6 * self.vel + 0.4 * (box - self.box)
        self.box, self.cls = box.astype(float), cls
        self.hits += 1
        self.lost = 0


class ByteTracker:
    def __init__(self, high: float = 0.5, low: float = 0.1, match_iou: float = 0.2, lost_buffer: int = 30,
                 min_hits: int = 2):
        self.high, self.low, self.match_iou = high, low, match_iou
        self.lost_buffer, self.min_hits = lost_buffer, min_hits
        self.tracks: list[_Track] = []
        self.next_id = 1

    def _assign(self, tracks, boxes, thr):
        if not tracks or not len(boxes):
            return [], list(range(len(tracks))), list(range(len(boxes)))
        pred = np.array([t.predict() for t in tracks])
        iou = iou_matrix(pred, boxes)
        r, c = linear_sum_assignment(-iou)
        pairs = [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]
        mt = {i for i, _ in pairs}; md = {j for _, j in pairs}
        return pairs, [i for i in range(len(tracks)) if i not in mt], [j for j in range(len(boxes)) if j not in md]

    def update(self, boxes: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        """Devuelve (ids, boxes, cls) de los tracks confirmados en este fotograma."""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        hi, lo = conf >= self.high, (conf >= self.low) & (conf < self.high)
        bh, ch = boxes[hi], cls[hi]
        bl, cl = boxes[lo], cls[lo]
        out = []
        # 1ª etapa: detecciones de alta confianza
        pairs, un_t, un_d = self._assign(self.tracks, bh, self.match_iou)
        for i, j in pairs:
            self.tracks[i].update(bh[j], ch[j]); out.append(self.tracks[i])
        # 2ª etapa: tracks sin pareja contra detecciones de baja confianza (oclusiones)
        rest = [self.tracks[i] for i in un_t]
        pairs2, un_t2, _ = self._assign(rest, bl, 0.3)
        for i, j in pairs2:
            rest[i].update(bl[j], cl[j]); out.append(rest[i])
        for i in un_t2:
            t = rest[i]
            t.lost += 1
            t.box = t.predict()
        # nuevos tracks
        for j in un_d:
            t = _Track(self.next_id, bh[j], ch[j]); self.next_id += 1
            self.tracks.append(t); out.append(t)
        self.tracks = [t for t in self.tracks if t.lost <= self.lost_buffer]
        conf_out = [t for t in out if t.hits >= self.min_hits]
        if not conf_out:
            return np.zeros(0, int), np.zeros((0, 4)), np.zeros(0, int)
        return (np.array([t.id for t in conf_out]), np.array([t.box for t in conf_out]),
                np.array([t.cls for t in conf_out], int))
