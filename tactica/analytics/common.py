"""Estructuras y utilidades compartidas del motor analítico."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..pitch import GOAL_AREA_WIDTH, PENALTY_WIDTH

OFF_PHASES = ["salida", "construccion", "ultimo_tercio", "transicion_ofensiva", "abp_ofensiva"]
DEF_PHASES = ["bloque_alto", "bloque_medio", "bloque_bajo", "transicion_defensiva", "abp_defensiva"]
PHASES = OFF_PHASES + DEF_PHASES
PHASE_LABELS = {
    "salida": "Salida de balón", "construccion": "Construcción / progresión",
    "ultimo_tercio": "Ataque en último tercio", "transicion_ofensiva": "Transición ofensiva",
    "abp_ofensiva": "ABP ofensiva", "bloque_alto": "Bloque alto / presión",
    "bloque_medio": "Bloque medio", "bloque_bajo": "Bloque bajo",
    "transicion_defensiva": "Transición defensiva", "abp_defensiva": "ABP defensiva",
}
PH_ID = {p: i for i, p in enumerate(PHASES)}
LANE_NAMES = ["banda izquierda", "carril interior izq.", "carril central", "carril interior der.", "banda derecha"]


@dataclass
class Match:
    """Datos de tracking ya limpios en arrays (T fotogramas analizados)."""
    t: np.ndarray                 # (T,) segundos
    ball: np.ndarray              # (T,2) balón limpio (NaN si desconocido)
    ball_obs: np.ndarray          # (T,) bool: observado (no interpolado)
    players: list                 # T arrays (n,4): tid, team, x, y   (team 0/1; porteros ya asignados)
    dir: np.ndarray               # (T,2) +1 si el equipo ataca hacia x=L, -1 si hacia x=0
    L: float = 105.0
    W: float = 68.0
    fps: float = 10.0
    extra: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return len(self.t)

    def nx(self, x, team, i):
        """x normalizada: el equipo `team` ataca siempre hacia la derecha (portería propia en 0)."""
        return x if self.dir[i, team] > 0 else self.L - x

    def ny(self, y, team, i):
        """y normalizada: valores pequeños = izquierda del equipo atacante."""
        return y if self.dir[i, team] > 0 else self.W - y

    def idx(self, t: float) -> int:
        return int(np.clip(np.searchsorted(self.t, t), 0, self.T - 1))


def lane_edges(W: float, rows: int) -> np.ndarray:
    if rows == 5:
        c = W / 2
        return np.array([0, c - PENALTY_WIDTH / 2, c - GOAL_AREA_WIDTH / 2, c + GOAL_AREA_WIDTH / 2,
                         c + PENALTY_WIDTH / 2, W])
    return np.linspace(0, W, rows + 1)


def zone_of(nx: float, ny: float, L: float, W: float, cols: int, rows: int) -> tuple[int, int]:
    c = int(np.clip(nx / L * cols, 0, cols - 1))
    r = int(np.clip(np.searchsorted(lane_edges(W, rows), ny, side="right") - 1, 0, rows - 1))
    return c, r


def zone_name(c: int, r: int, cols: int, rows: int) -> str:
    third = ["primer tercio", "zona media", "último tercio"][min(2, int(c / cols * 3))]
    lane = LANE_NAMES[r] if rows == 5 else f"carril {r + 1}"
    return f"{third} · {lane}"


def runs(mask: np.ndarray):
    """Devuelve (inicio, fin_inclusive) de cada tramo True."""
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def xg(x_to_goal: float, y_off: float, penalty: bool = False) -> float:
    """xG aproximado por distancia y ángulo (logístico). Orientativo, no un modelo entrenado."""
    if penalty:
        return 0.76
    d = float(np.hypot(x_to_goal, y_off))
    a1, a2 = np.arctan2(y_off + 3.66, max(x_to_goal, 0.1)), np.arctan2(y_off - 3.66, max(x_to_goal, 0.1))
    angle = abs(a1 - a2)
    z = -1.23 + 1.89 * angle - 0.10 * d
    return round(float(1 / (1 + np.exp(-z))), 3)
