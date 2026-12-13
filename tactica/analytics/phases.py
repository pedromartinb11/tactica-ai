"""Fases del juego por fotograma y su agrupación en jugadas (segmentos → clips)."""
from __future__ import annotations

import numpy as np

from ..config import TacticalConfig
from .common import PH_ID, PHASES, Match, runs

NONE = -1


def possession_chains(m: Match, pos: np.ndarray, events: list[dict], oop=None):
    """Cada posesión: equipo, inicio, fin y cómo empezó (recuperación, ABP, saque…)."""
    chains = []
    sp = [e for e in events if e["type"] == "set_piece"]
    rec = [e for e in events if e["type"] == "recovery"]
    last_team, last_end_t, last_end_i = -1, -1e9, 0
    oop = np.zeros(m.T, bool) if oop is None else oop
    for s, e in runs(pos >= 0):
        # dentro de un tramo con posesión puede haber cambios de equipo
        cur = s
        for i in range(s + 1, e + 2):
            if i > e or pos[i] != pos[cur]:
                team = int(pos[cur]); t0 = m.t[cur]
                start = "organizada"
                spm = [x for x in sp if x["team"] == team and -2.0 <= x["t"] - t0 <= 6.0]
                if spm:
                    start = spm[0]["subtype"]
                elif oop[last_end_i:cur + 1].any():
                    start = "reanudacion"  # el balón salió del campo: saque no detectado
                elif any(r["team"] == team and abs(r["t"] - t0) <= 1.5 for r in rec) or \
                        (last_team == 1 - team and t0 - last_end_t < 3.0):
                    start = "recuperacion"
                chains.append({"team": team, "s": cur, "e": i - 1, "start": start,
                               "start_nx": float(m.nx(m.ball[cur, 0], team, cur)) if not np.isnan(m.ball[cur, 0]) else 0.0})
                last_team, last_end_t, last_end_i = team, m.t[i - 1], i - 1
                cur = i
    return chains


def shape(p: np.ndarray, team: int, m: Match, i: int):
    """Altura del bloque, anchura y longitud del equipo (sin el portero)."""
    q = p[p[:, 1] == team]
    if len(q) < 5:
        return None
    nx = m.nx(q[:, 2], team, i)
    order = np.argsort(nx)
    out = q[order[1:]] if nx[order[0]] < 20 else q  # quitar el más retrasado si es el portero
    onx = m.nx(out[:, 2], team, i)
    return {"height": float(onx.mean()), "deepest": float(onx.min()),
            "width": float(np.ptp(out[:, 3])), "length": float(np.ptp(onx))}


def frame_phases(m: Match, pos: np.ndarray, chains, cfg: TacticalConfig):
    """Devuelve (T,2) con el id de fase de cada equipo y (T,2,4) con métricas de forma."""
    ph = np.full((m.T, 2), NONE, int)
    shp = np.full((m.T, 2, 4), np.nan)
    chain_at = np.full(m.T, -1)
    for k, c in enumerate(chains):
        chain_at[c["s"]:c["e"] + 1] = k
    for i in range(m.T):
        for tm in (0, 1):
            s = shape(m.players[i], tm, m, i)
            if s:
                shp[i, tm] = [s["height"], s["deepest"], s["width"], s["length"]]
        k = chain_at[i]
        if k < 0:
            continue
        c = chains[k]
        P, D = c["team"], 1 - c["team"]
        age = m.t[i] - m.t[c["s"]]
        bx = m.ball[i, 0]
        nxb = m.nx(bx, P, i) if not np.isnan(bx) else c["start_nx"]
        abp = c["start"] in ("corner", "free_kick", "penalty") or \
            (c["start"] == "throw_in" and c["start_nx"] > cfg.third_2)
        if abp and age <= cfg.set_piece_window_s:
            ph[i, P], ph[i, D] = PH_ID["abp_ofensiva"], PH_ID["abp_defensiva"]
            continue
        if c["start"] == "recuperacion" and age <= cfg.transition_window_s:
            ph[i, P], ph[i, D] = PH_ID["transicion_ofensiva"], PH_ID["transicion_defensiva"]
            continue
        if nxb < cfg.third_1:
            ph[i, P] = PH_ID["salida"]
        elif nxb < cfg.third_2:
            ph[i, P] = PH_ID["construccion"]
        else:
            ph[i, P] = PH_ID["ultimo_tercio"]
        h = shp[i, D, 0]
        if not np.isnan(h):
            ph[i, D] = PH_ID["bloque_bajo"] if h < cfg.low_block_max_m else (
                PH_ID["bloque_medio"] if h < cfg.mid_block_max_m else PH_ID["bloque_alto"])
    return ph, shp


def segments(m: Match, ph: np.ndarray, events: list[dict], cfg: TacticalConfig):
    """Agrupa fotogramas en jugadas por fase y calcula cómo acabó cada una."""
    segs = []
    gap = int(1.0 * m.fps)
    for tm in (0, 1):
        for pid, name in enumerate(PHASES):
            mask = ph[:, tm] == pid
            # cerrar huecos cortos
            rr = runs(mask)
            merged = []
            for s, e in rr:
                if merged and s - merged[-1][1] <= gap:
                    merged[-1][1] = e
                else:
                    merged.append([s, e])
            min_s = 1.5 if name.startswith(("transicion", "abp")) else cfg.min_segment_s
            for s, e in merged:
                t0, t1 = float(m.t[s]), float(m.t[e])
                if t1 - t0 < min_s:
                    continue
                segs.append({"team": tm, "phase": name, "start": round(t0, 2), "end": round(t1, 2),
                             "s": int(s), "e": int(e)})
    segs.sort(key=lambda x: x["start"])
    for n, sg in enumerate(segs):
        sg["id"] = f"s{n}"
        sg["outcome"] = segment_outcome(sg, events, segs)
        sg["clip"] = [round(max(0.0, sg["start"] - cfg.clip_pre_s), 2), round(sg["end"] + cfg.clip_post_s, 2)]
    return segs


def segment_outcome(sg, events, segs) -> str:
    tm, t0, t1 = sg["team"], sg["start"], sg["end"] + 1.0
    win = [e for e in events if t0 <= e["t"] <= t1]
    offensive = sg["phase"] in ("salida", "construccion", "ultimo_tercio", "transicion_ofensiva", "abp_ofensiva")
    if offensive:
        if any(e["type"] == "shot" and e["team"] == tm and e.get("possible_goal") for e in win):
            return "gol"
        if any(e["type"] == "shot" and e["team"] == tm for e in win):
            return "tiro"
        if any(e["type"] == "loss" and e["team"] == tm for e in win):
            return "perdida"
        if any(e["type"] == "ball_out" and e["team"] == tm for e in win):
            return "fuera"
        nxt = [s for s in segs if s["team"] == tm and 0 <= s["start"] - sg["end"] <= 1.5 and s is not sg]
        order = {"salida": 0, "construccion": 1, "ultimo_tercio": 2}
        if nxt and sg["phase"] in order and order.get(nxt[0]["phase"], -1) > order[sg["phase"]]:
            return "progresa"
        return "continua"
    if any(e["type"] == "shot" and e["team"] != tm and e.get("possible_goal") for e in win):
        return "gol_concedido"
    if any(e["type"] == "shot" and e["team"] != tm for e in win):
        return "tiro_concedido"
    if any(e["type"] == "recovery" and e["team"] == tm for e in win):
        return "recupera"
    if any(e["type"] == "foul" and e["team"] == tm for e in win):
        return "falta"
    return "sin_recuperar"
