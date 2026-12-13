"""Generador de partidos sintéticos (tracking ya en metros).

Sirve para dos cosas: probar el motor analítico con jugadas cuyo resultado se
conoce de antemano, y tener un partido de demostración en la web sin subir vídeo.
"""
from __future__ import annotations

import numpy as np

L, W = 105.0, 68.0
BASE = np.array([[5, 34], [20, 10], [18, 26], [18, 42], [20, 58], [38, 15], [35, 34], [38, 53],
                 [55, 12], [58, 34], [55, 56]], float)


class Sim:
    def __init__(self, fps=10.0, seed=0):
        self.fps, self.rng = fps, np.random.default_rng(seed)
        self.t = 0.0
        self.dir0 = 1
        self.ball = np.array([L / 2, W / 2])
        self.ball_visible = True
        self.pl = np.zeros((22, 2))
        for k in (0, 1):
            self.pl[k * 11:(k + 1) * 11] = self.formation(k, L / 2)
        self.frames = []
        self.holder = None

    # --- utilidades ---
    def d(self, team):
        return self.dir0 if team == 0 else -self.dir0

    def to_abs(self, team, nx, ny):
        return np.array([nx, ny]) if self.d(team) > 0 else np.array([L - nx, W - ny])

    def formation(self, team, ball_x):
        bnx = ball_x if self.d(team) > 0 else L - ball_x
        shift = np.clip((bnx - 52.5) * 0.45, -12, 25)
        pos = BASE.copy()
        pos[1:, 0] = np.clip(pos[1:, 0] + shift, 8, 92)
        return np.array([self.to_abs(team, *p) for p in pos])

    def idx(self, team, i):
        return team * 11 + i

    def _step(self, n_hold=None):
        target = np.vstack([self.formation(0, self.ball[0]), self.formation(1, self.ball[0])])
        dt = 1 / self.fps
        for j in range(22):
            if j == n_hold:
                continue
            delta = target[j] - self.pl[j]
            dist = np.linalg.norm(delta)
            if dist > 1e-6:
                self.pl[j] += delta / dist * min(dist, 6.0 * dt)
            # no invadir el radio de control del balón por accidente
            vb = self.pl[j] - self.ball
            if np.linalg.norm(vb) < 3.0:
                self.pl[j] = self.ball + (vb / (np.linalg.norm(vb) + 1e-6)) * 3.0
        if n_hold is not None:
            self.pl[n_hold] = self.ball + np.array([-0.6 * np.sign(self.d(n_hold // 11)), 0.3])
        p = [[j + 1, j // 11, round(float(x + self.rng.normal(0, 0.15)), 2),
              round(float(y + self.rng.normal(0, 0.15)), 2)] for j, (x, y) in enumerate(self.pl)]
        b = None
        if self.ball_visible and self.rng.random() > 0.08:  # 8 % de fotogramas sin balón detectado
            b = [round(float(self.ball[0] + self.rng.normal(0, 0.1)), 2),
                 round(float(self.ball[1] + self.rng.normal(0, 0.1)), 2)]
        self.frames.append({"f": len(self.frames), "t": round(self.t, 3), "p": p, "b": b})
        self.t += dt

    # --- acciones ---
    def hold(self, team, i, dur=1.0, to=None):
        n = self.idx(team, i)
        steps = max(1, int(dur * self.fps))
        start = self.ball.copy()
        end = self.to_abs(team, *to) if to is not None else start
        for s in range(steps):
            self.ball = start + (end - start) * (s + 1) / steps
            self._step(n)

    def pass_(self, team, i, team2, j, to, speed=16.0):
        """Pase a (nx, ny) en perspectiva de `team`. Si team2 != team es interceptado."""
        target = self.to_abs(team, *to)
        n2 = self.idx(team2, j)
        start = self.ball.copy()
        dist = np.linalg.norm(target - start)
        steps = max(2, int(dist / speed * self.fps))
        self.pl[n2] = target + np.array([0.8, 0.0])
        for s in range(steps):
            self.ball = start + (target - start) * (s + 1) / steps
            self._step(n2 if s == steps - 1 else None)
        self.hold(team2, j, 1.2)

    def shot(self, team, i, ny_goal, speed=26.0, out=True):
        gx = L if self.d(team) > 0 else 0.0
        target = np.array([gx + (3 if gx > 0 else -3), ny_goal if self.d(team) > 0 else W - ny_goal])
        start = self.ball.copy()
        steps = max(2, int(np.linalg.norm(target - start) / speed * self.fps))
        for s in range(steps):
            self.ball = start + (target - start) * (s + 1) / steps
            self._step(None)
        self.ball_visible = False
        for _ in range(int(2 * self.fps)):
            self._step(None)
        self.ball_visible = True

    def still(self, team, i, at, dur=3.5):
        self.ball = self.to_abs(team, *at)
        n = self.idx(team, i)
        for _ in range(int(dur * self.fps)):
            self.pl[n] = self.ball + np.array([-1.0 * np.sign(self.d(team)), 0.0])
            self._step(n)

    def duel_loss(self, team, i, j, carry_to):
        """El jugador i de `team` pierde el balón en un duelo con j rival."""
        opp = 1 - team
        no = self.idx(opp, j)
        self.pl[no] = self.ball + np.array([0.9 * np.sign(self.d(team)), 0.0])
        self.hold(opp, j, 1.5, to=carry_to)

    def tracking(self) -> dict:
        return {"meta": {"fps": self.fps, "frames": len(self.frames), "duration": self.t, "width": 1920,
                         "height": 1080, "analysis_fps": self.fps, "step": 1, "calibration_quality": "buena",
                         "camera_mode": "fixed", "ball_detection_rate": 0.92, "pitch": {"length": L, "width": W},
                         "synthetic": True},
                "team_colors": [[220, 40, 60], [40, 90, 220]], "frames": self.frames}


def demo_match(seed: int = 0, repeats: int = 4) -> dict:
    """Partido corto con jugadas tipo: salida, construcción, contraataque, ABP, pérdidas en salida…"""
    s = Sim(seed=seed)
    for _ in range(repeats):
        # 1) saque de puerta del equipo 0 y salida limpia → construcción → último tercio → tiro a puerta
        s.still(0, 0, (5, 34), 3.0)
        s.pass_(0, 0, 0, 2, (16, 24))
        s.hold(0, 2, 1.5, to=(24, 24))
        s.pass_(0, 2, 0, 6, (38, 34))
        s.pass_(0, 6, 0, 7, (52, 50))
        s.hold(0, 7, 2.0, to=(64, 54))
        s.pass_(0, 7, 0, 10, (80, 60))
        s.pass_(0, 10, 0, 9, (92, 36))
        s.shot(0, 9, 35.0)
        # gol → saque de centro del equipo 1
        s.still(1, 9, (52.5, 34), 4.0)
        s.pass_(1, 9, 1, 6, (42, 34))
        s.pass_(1, 6, 1, 5, (50, 18))
        # 2) pase interceptado por el equipo 0 en zona media → transición → tiro fuera
        s.pass_(1, 5, 0, 6, (62, 25))
        s.hold(0, 6, 1.5, to=(70, 30))
        s.pass_(0, 6, 0, 9, (86, 40))
        s.shot(0, 9, 46.0)
        # 3) saque de puerta del equipo 1 y pérdidas en su primer tercio (pérdida peligrosa)
        s.still(1, 0, (5, 34), 3.0)
        s.pass_(1, 0, 1, 1, (14, 12))
        s.hold(1, 1, 1.2, to=(18, 12))
        s.duel_loss(1, 1, 8, (20, 20))
        s.pass_(0, 8, 0, 9, (90, 33))
        s.shot(0, 9, 33.0)
        # 4) córner del equipo 0
        s.still(0, 10, (105, 68), 3.0)
        s.pass_(0, 10, 0, 3, (97, 36), speed=18)
        s.shot(0, 3, 30.0)
        # 5) falta: tiro libre del equipo 1 en su campo
        s.still(1, 6, (40, 30), 4.0)
        s.pass_(1, 6, 1, 7, (55, 45))
        s.hold(1, 7, 1.0, to=(60, 45))
        s.pass_(1, 7, 0, 4, (68, 50))  # pérdida del equipo 1
        s.hold(0, 4, 1.0)
        s.still(0, 0, (5, 34), 0.1)
    # descanso: cambio de campo
    s.dir0 = -1
    for _ in range(int(3 * s.fps)):
        s._step(None)
    for _ in range(repeats):
        s.still(0, 0, (5, 34), 3.0)
        s.pass_(0, 0, 0, 2, (16, 24))
        s.pass_(0, 2, 0, 6, (40, 34))
        s.pass_(0, 6, 0, 9, (80, 34))
        s.shot(0, 9, 36.0)
    return s.tracking()
