"""Estadísticas de equipo, mapas de zonas y mapas de calor."""
from __future__ import annotations

import numpy as np

from ..config import TacticalConfig
from .common import PHASES, zone_name, zone_of


def norm_event(e: dict, dir_at, L: float, W: float) -> dict:
    """Añade nx/ny (perspectiva del equipo del evento, atacando hacia la derecha)."""
    d = dir_at(e["t"], e["team"])
    f = (lambda x: x) if d > 0 else (lambda x: L - x)
    g = (lambda y: y) if d > 0 else (lambda y: W - y)
    e = dict(e)
    e["nx"], e["ny"] = round(f(e["x"]), 2), round(g(e["y"]), 2)
    if "end_x" in e:
        e["end_nx"], e["end_ny"] = round(f(e["end_x"]), 2), round(g(e["end_y"]), 2)
    return e


def team_stats(events, base, cfg: TacticalConfig, L: float, W: float) -> dict:
    out = {}
    pos_time = base["possession_time"]
    tot = max(1e-6, pos_time[0] + pos_time[1])
    for k in (0, 1):
        o = 1 - k
        ev = [e for e in events if e["team"] == k]
        evo = [e for e in events if e["team"] == o]
        passes = [e for e in ev if e["type"] == "pass"]
        comp = [e for e in passes if e.get("outcome") == "completado"]
        shots = [e for e in ev if e["type"] == "shot"]
        losses = [e for e in ev if e["type"] == "loss"]
        recs = [e for e in ev if e["type"] == "recovery"]
        drib = [e for e in ev if e["type"] == "dribble"]
        third = lambda e: 0 if e["nx"] < cfg.third_1 else (1 if e["nx"] < cfg.third_2 else 2)
        # PPDA: pases del rival en su 60 % / acciones defensivas nuestras en esa zona
        opp_pass = [e for e in evo if e["type"] == "pass" and e["nx"] < 0.6 * L]
        def_act = [e for e in ev if e["type"] in ("recovery", "foul") and e["nx"] > 0.4 * L]
        sp = {}
        for e in ev:
            if e["type"] == "set_piece":
                sp[e["subtype"]] = sp.get(e["subtype"], 0) + 1
        out[k] = {
            "possession_pct": round(100 * pos_time[k] / tot, 1),
            "passes": len(passes), "passes_completed": len(comp),
            "pass_accuracy": round(100 * len(comp) / len(passes), 1) if passes else None,
            "progressive_passes": sum(1 for e in comp if e.get("progressive")),
            "passes_into_final_third": sum(1 for e in comp if e.get("into_final_third")),
            "progressive_carries": sum(1 for e in ev if e["type"] == "carry"),
            "shots": len(shots), "shots_on_target": sum(1 for e in shots if e.get("on_target")),
            "xg": round(sum(e.get("xg", 0) for e in shots), 2),
            "possible_goals": sum(1 for e in shots if e.get("possible_goal")),
            "goals_manual": sum(1 for e in ev if e["type"] == "goal"),
            "losses": len(losses), "losses_by_third": [sum(1 for e in losses if third(e) == j) for j in range(3)],
            "recoveries": len(recs), "recoveries_by_third": [sum(1 for e in recs if third(e) == j) for j in range(3)],
            "dribbles": len(drib), "dribbles_won": sum(1 for e in drib if e.get("outcome") == "exitoso"),
            "fouls": sum(1 for e in ev if e["type"] == "foul"),
            "set_pieces": sp,
            "corners": sp.get("corner", 0),
            "ppda": round(len(opp_pass) / len(def_act), 1) if def_act else None,
        }
    return out


def zone_maps(events, cfg: TacticalConfig, L, W) -> dict:
    cols, rows = cfg.zone_cols, cfg.zone_rows
    res = {}
    for k in (0, 1):
        maps = {}
        for typ in ("loss", "recovery", "shot", "pass"):
            g = np.zeros((rows, cols), int)
            for e in events:
                if e["team"] == k and e["type"] == typ:
                    c, r = zone_of(e["nx"], e["ny"], L, W, cols, rows)
                    g[r, c] += 1
            maps[typ] = g.tolist()
        res[k] = maps
    res["names"] = [[zone_name(c, r, cols, rows) for c in range(cols)] for r in range(rows)]
    return res


def heatmaps(m, pos, cfg: TacticalConfig) -> dict:
    """Ocupación de cada equipo (perspectiva propia) y del balón cuando lo tiene."""
    C, R = cfg.heat_cols, cfg.heat_rows
    res = {}
    for k in (0, 1):
        occ = np.zeros((R, C)); ball = np.zeros((R, C))
        for i in range(0, m.T, max(1, int(m.fps / 2))):
            p = m.players[i]
            q = p[p[:, 1] == k]
            if len(q):
                nx = m.nx(q[:, 2], k, i); ny = m.ny(q[:, 3], k, i)
                ci = np.clip((nx / m.L * C).astype(int), 0, C - 1); ri = np.clip((ny / m.W * R).astype(int), 0, R - 1)
                np.add.at(occ, (ri, ci), 1)
            if pos[i] == k and not np.isnan(m.ball[i, 0]):
                bx, by = m.nx(m.ball[i, 0], k, i), m.ny(m.ball[i, 1], k, i)
                ball[min(R - 1, max(0, int(by / m.W * R))), min(C - 1, max(0, int(bx / m.L * C)))] += 1
        res[k] = {"players": (occ / max(1, occ.max())).round(3).tolist(),
                  "ball": (ball / max(1, ball.max())).round(3).tolist()}
    return res


def phase_summary(m, ph, shp, segs) -> dict:
    dt = 1.0 / m.fps
    res = {}
    for k in (0, 1):
        d = {}
        for pid, name in enumerate(PHASES):
            mask = ph[:, k] == pid
            if not mask.any():
                continue
            sh = shp[mask, k]
            ss = [s for s in segs if s["team"] == k and s["phase"] == name]
            outcomes = {}
            for s in ss:
                outcomes[s["outcome"]] = outcomes.get(s["outcome"], 0) + 1
            d[name] = {"seconds": round(float(mask.sum() * dt), 1), "segments": len(ss), "outcomes": outcomes,
                       "block_height": _nm(sh[:, 0]), "width": _nm(sh[:, 2]), "length": _nm(sh[:, 3])}
        res[k] = d
    return res


def _nm(a):
    a = a[~np.isnan(a)]
    return round(float(a.mean()), 1) if len(a) else None
