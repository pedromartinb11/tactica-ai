"""Del tracking en bruto a un `Match` limpio: balón filtrado, sentido de ataque y porteros."""
from __future__ import annotations

import numpy as np

from .common import Match

MAX_BALL_SPEED = 45.0   # m/s (un disparo muy fuerte ronda 35)
MAX_GAP_S = 1.5         # huecos de balón que se interpolan


def clean_ball(t: np.ndarray, ball: np.ndarray):
    b = ball.copy()
    obs = ~np.isnan(b[:, 0])
    # 1) eliminar saltos imposibles (falsos positivos aislados)
    idx = np.where(obs)[0]
    for _ in range(2):
        if len(idx) < 3:
            break
        keep = np.ones(len(idx), bool)
        for j in range(1, len(idx) - 1):
            a, c, n = idx[j - 1], idx[j], idx[j + 1]
            v_in = np.linalg.norm(b[c] - b[a]) / max(t[c] - t[a], 1e-3)
            v_out = np.linalg.norm(b[n] - b[c]) / max(t[n] - t[c], 1e-3)
            v_skip = np.linalg.norm(b[n] - b[a]) / max(t[n] - t[a], 1e-3)
            if v_in > MAX_BALL_SPEED and v_out > MAX_BALL_SPEED and v_skip < MAX_BALL_SPEED:
                keep[j] = False
        b[idx[~keep]] = np.nan
        idx = idx[keep]
    obs = ~np.isnan(b[:, 0])
    # 2) interpolar huecos cortos
    idx = np.where(obs)[0]
    for a, c in zip(idx[:-1], idx[1:]):
        if c - a > 1 and t[c] - t[a] <= MAX_GAP_S:
            w = (t[a + 1:c] - t[a]) / (t[c] - t[a])
            b[a + 1:c] = b[a] + w[:, None] * (b[c] - b[a])
    return b, obs


def directions(t: np.ndarray, players: list, fps: float, L: float) -> np.ndarray:
    """Sentido de ataque de cada equipo. Detecta solo el cambio de campo del descanso."""
    T = len(t)
    diff = np.full(T, np.nan)
    for i, p in enumerate(players):
        a, b = p[p[:, 1] == 0], p[p[:, 1] == 1]
        if len(a) >= 3 and len(b) >= 3:
            diff[i] = a[:, 2].mean() - b[:, 2].mean()
    s = np.nan_to_num(np.sign(diff))
    win = max(3, int(fps * 120))
    k = np.ones(win)
    num = np.convolve(s, k, "same")
    den = np.convolve((~np.isnan(diff)).astype(float), k, "same")
    sm = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    # rellenar huecos con el valor conocido más cercano
    known = np.where(~np.isnan(sm) & (sm != 0))[0]
    if len(known) == 0:
        sm = np.full(T, -1.0)
    else:
        near = known[np.clip(np.searchsorted(known, np.arange(T)), 0, len(known) - 1)]
        sm = np.where(np.isnan(sm) | (sm == 0), sm[near], sm)
    d0 = np.where(sm < 0, 1, -1)  # equipo 0 a la izquierda → ataca hacia la derecha
    return np.c_[d0, -d0]


def assign_goalkeepers(players: list, d: np.ndarray, L: float) -> list:
    """Tracks sin equipo (-2) cerca de una portería = portero del equipo que la defiende."""
    out = []
    for i, p in enumerate(players):
        if not len(p):
            out.append(p); continue
        p = p.copy()
        unk = p[:, 1] == -2
        if unk.any():
            left_owner = 0 if d[i, 0] > 0 else 1  # quien ataca a la derecha defiende la izquierda
            x = p[unk, 2]
            team = np.where(x < 22, left_owner, np.where(x > L - 22, 1 - left_owner, -1))
            p[unk, 1] = team
        out.append(p[p[:, 1] >= 0])
    return out


def prepare(tracking: dict) -> Match:
    meta = tracking["meta"]
    L, W = meta["pitch"]["length"], meta["pitch"]["width"]
    frames = tracking["frames"]
    t = np.array([f["t"] for f in frames], float)
    ball = np.array([f["b"] if f["b"] else [np.nan, np.nan] for f in frames], float).reshape(-1, 2)
    players = [np.array(f["p"], float).reshape(-1, 4) for f in frames]
    fps = meta.get("analysis_fps", 10.0)
    known = [p[p[:, 1] >= 0] for p in players]
    d = directions(t, known, fps, L)
    players = assign_goalkeepers(players, d, L)
    b, obs = clean_ball(t, ball)
    return Match(t=t, ball=b, ball_obs=obs, players=players, dir=d, L=L, W=W, fps=fps)
