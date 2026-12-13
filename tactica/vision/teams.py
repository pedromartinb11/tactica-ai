"""Separación de equipos por color de camiseta.

Para cada track se toman recortes del torso, se elimina el césped y se calcula
el color medio en espacio Lab (perceptualmente uniforme). Con KMeans(k=2) se
obtienen los dos equipos; los tracks muy alejados de ambos centros son árbitros
o porteros (que se asignan después por su posición en el campo).
"""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

TEAM_A, TEAM_B, OTHER = 0, 1, -1


def torso_color(frame: np.ndarray, box) -> np.ndarray | None:
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    if h < 12 or w < 5:
        return None
    # torso: 15–50 % de la altura, 20–80 % de la anchura
    crop = frame[max(0, y1 + int(0.15 * h)):y1 + int(0.5 * h), max(0, x1 + int(0.2 * w)):x1 + int(0.8 * w)]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (12, 16), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255)) > 0
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    keep = ~grass.reshape(-1)
    if keep.sum() < 20:
        return None
    return np.median(lab[keep], axis=0)


class TeamClassifier:
    def __init__(self, max_samples: int = 25):
        self.samples: dict[int, list[np.ndarray]] = defaultdict(list)
        self.max_samples = max_samples
        self.track_team: dict[int, int] = {}
        self.centers: np.ndarray | None = None
        self.team_rgb: list[list[int]] = [[200, 50, 50], [50, 80, 200]]

    def add(self, frame: np.ndarray, track_ids, boxes, roles):
        for tid, box, role in zip(track_ids, boxes, roles):
            if role == "referee":
                self.track_team[int(tid)] = OTHER
                continue
            s = self.samples[int(tid)]
            if len(s) < self.max_samples:
                c = torso_color(frame, box)
                if c is not None:
                    s.append(c)

    def fit(self):
        feats, ids = [], []
        for tid, s in self.samples.items():
            if len(s) >= 2:
                feats.append(np.median(np.array(s), axis=0)); ids.append(tid)
        if len(feats) < 4:
            return
        X = np.array(feats)
        weights = np.array([len(self.samples[t]) for t in ids], float)
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X, sample_weight=weights)
        self.centers = km.cluster_centers_
        d = np.linalg.norm(X[:, None, :] - self.centers[None], axis=2)
        lab = d.argmin(1)
        # distancia típica dentro del cluster → umbral de "no es de ningún equipo"
        intra = np.array([np.median(d[lab == k, k]) if (lab == k).any() else 10 for k in (0, 1)])
        for tid, row, k in zip(ids, d, lab):
            if self.track_team.get(tid) == OTHER:
                continue
            self.track_team[tid] = OTHER if row[k] > max(3.5 * intra[k], 25) else int(k)
        for k in (0, 1):
            lab_px = np.uint8([[self.centers[k]]])
            self.team_rgb[k] = cv2.cvtColor(lab_px, cv2.COLOR_LAB2RGB)[0, 0].tolist()

    def team_of(self, tid: int) -> int:
        if tid in self.track_team:
            return self.track_team[tid]
        s = self.samples.get(tid)
        if self.centers is None or not s:
            return OTHER
        return int(np.linalg.norm(self.centers - np.median(np.array(s), axis=0), axis=1).argmin())
