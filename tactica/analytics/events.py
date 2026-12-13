"""Detección de eventos a partir del tracking: posesión, pases, pérdidas, recuperaciones,
tiros, ABP, faltas (inferidas), regates y conducciones."""
from __future__ import annotations

import numpy as np

from ..config import TacticalConfig
from .common import Match, runs, xg


def ball_velocity(m: Match) -> np.ndarray:
    v = np.full((m.T, 2), np.nan)
    if m.T >= 3:
        dt = (m.t[2:] - m.t[:-2])[:, None]
        v[1:-1] = (m.ball[2:] - m.ball[:-2]) / np.maximum(dt, 1e-3)
    return v


def controllers(m: Match, R: float):
    """Jugador más cercano al balón dentro del radio de control en cada fotograma."""
    tid = np.full(m.T, -1); team = np.full(m.T, -1)
    for i in range(m.T):
        b = m.ball[i]
        p = m.players[i]
        if np.isnan(b[0]) or not len(p):
            continue
        d = np.hypot(p[:, 2] - b[0], p[:, 3] - b[1])
        j = int(d.argmin())
        if d[j] <= R:
            tid[i], team[i] = int(p[j, 0]), int(p[j, 1])
    return tid, team


def out_of_play(m: Match) -> np.ndarray:
    b = m.ball
    with np.errstate(invalid="ignore"):
        return (b[:, 0] < -0.5) | (b[:, 0] > m.L + 0.5) | (b[:, 1] < -0.5) | (b[:, 1] > m.W + 0.5)


def build_touches(m: Match, tid, team, cfg: TacticalConfig):
    """Tramos de control de un mismo jugador (se toleran huecos cortos sin control)."""
    gap = max(1, int(0.6 * m.fps))
    touches = []
    for s, e in runs(tid >= 0):
        # dentro de un tramo puede cambiar el jugador
        cur = s
        for i in range(s + 1, e + 2):
            if i > e or tid[i] != tid[cur]:
                touches.append([int(tid[cur]), int(team[cur]), cur, i - 1])
                cur = i
    merged = []
    for tc in touches:
        if merged and merged[-1][0] == tc[0] and tc[2] - merged[-1][3] <= gap:
            merged[-1][3] = tc[3]
        else:
            merged.append(tc)
    # quitar toques rivales muy breves entre dos toques del mismo equipo (balón dividido)
    min_frames = max(1, int(cfg.possession_switch_s * m.fps))
    clean = []
    for k, tc in enumerate(merged):
        if 0 < k < len(merged) - 1:
            a, b = merged[k - 1], merged[k + 1]
            if a[1] == b[1] != tc[1] and tc[3] - tc[2] + 1 < min_frames:
                continue
        clean.append(tc)
    return clean


def possession_timeline(m: Match, touches, oop, cfg: TacticalConfig) -> np.ndarray:
    pos = np.full(m.T, -1)
    carry = int(cfg.loose_ball_carry_s * m.fps)
    for k, (tid, team, s, e) in enumerate(touches):
        pos[s:e + 1] = team
        nxt = touches[k + 1][2] if k + 1 < len(touches) else m.T
        end = min(nxt, e + 1 + carry)
        # el balón en el aire (pase, despeje) sigue siendo del último equipo, salvo si sale del campo
        seg = np.arange(e + 1, end)
        if len(seg):
            stop = np.where(oop[seg])[0]
            seg = seg[: stop[0]] if len(stop) else seg
            if k + 1 < len(touches) and touches[k + 1][1] == team:
                pos[seg] = team
            else:
                pos[seg[: max(1, len(seg) // 2)]] = team
    pos[oop] = -1
    return pos


def _ev(events, typ, team, i, m: Match, x, y, **kw):
    e = {"type": typ, "team": int(team), "t": round(float(m.t[i]), 2), "x": round(float(x), 2),
         "y": round(float(y), 2), "auto": True}
    e.update(kw)
    events.append(e)
    return e


def detect_set_pieces(m: Match, v, cfg: TacticalConfig, tid, team):
    """Balón quieto un tiempo y luego golpeado → reanudación. Se clasifica por su posición."""
    # velocidad suavizada (ventana ~1 s): el ruido de detección no debe "mover" un balón parado
    w = max(1, int(0.5 * m.fps))
    b = m.ball
    sm = np.full_like(b, np.nan)
    for i in range(m.T):
        seg = b[max(0, i - w):i + w + 1]
        if (~np.isnan(seg[:, 0])).sum() >= max(2, w):
            sm[i] = np.nanmean(seg, axis=0)
    sp_ = np.full(m.T, np.nan)
    sp_[w:-w] = np.hypot(*(sm[2 * w:] - sm[:-2 * w]).T) / np.maximum(m.t[2 * w:] - m.t[:-2 * w], 1e-3)
    still = (sp_ < cfg.stationary_speed_ms) & ~np.isnan(sp_)
    out = []
    L, W = m.L, m.W
    for s, e in runs(still):
        dur = m.t[e] - m.t[s]
        x, y = np.nanmedian(m.ball[s:e + 1, 0]), np.nanmedian(m.ball[s:e + 1, 1])
        corners = [(0, 0), (L, 0), (0, W), (L, W)]
        if min(np.hypot(x - cx, y - cy) for cx, cy in corners) <= 3:
            kind, need = "corner", cfg.set_piece_min_still_s
        elif y <= 1.5 or y >= W - 1.5:
            kind, need = "throw_in", cfg.set_piece_min_still_s
        elif (x <= 6.5 or x >= L - 6.5) and abs(y - W / 2) <= 10:
            kind, need = "goal_kick", cfg.set_piece_min_still_s
        elif np.hypot(x - L / 2, y - W / 2) <= 2.5:
            kind, need = "kick_off", 2.5
        elif min(np.hypot(x - 11, y - W / 2), np.hypot(x - (L - 11), y - W / 2)) <= 1.2:
            kind, need = "penalty", 2.5
        else:
            kind, need = "free_kick", 2.5
        if dur < need:
            continue
        # equipo ejecutor: primer control tras la reanudación
        j_end = min(m.T, e + int(3 * m.fps))
        ctrl = [team[j] for j in range(max(s, e - int(0.5 * m.fps)), j_end) if team[j] >= 0]
        if not ctrl:
            continue
        out.append({"kind": kind, "team": int(ctrl[0]), "i": int(e), "x": float(x), "y": float(y)})
    return out


def detect_events(m: Match, cfg: TacticalConfig):
    v = ball_velocity(m)
    tid, team = controllers(m, cfg.control_radius_m)
    oop = out_of_play(m)
    touches = build_touches(m, tid, team, cfg)
    pos = possession_timeline(m, touches, oop, cfg)
    events: list[dict] = []
    nx = m.nx

    # --- reanudaciones (ABP, saques) y faltas inferidas ---
    set_pieces = detect_set_pieces(m, v, cfg, tid, team)
    sp_frames = set()
    for sp in set_pieces:
        i = sp["i"]
        _ev(events, "set_piece", sp["team"], i, m, sp["x"], sp["y"], subtype=sp["kind"])
        sp_frames.update(range(max(0, i - int(4 * m.fps)), i + 1))
        if sp["kind"] in ("free_kick", "penalty"):
            # si nadie sacó de banda/fondo, un libre directo/indirecto implica falta del rival
            _ev(events, "foul", 1 - sp["team"], i, m, sp["x"], sp["y"], inferred=True,
                confidence="media", note="Inferida de un tiro libre")

    # --- pases, pérdidas y recuperaciones ---
    for a, b in zip(touches[:-1], touches[1:]):
        _, ta, sa, ea = a
        _, tb, sb, eb = b
        gap = range(ea + 1, sb)
        if any(oop[j] for j in gap):
            _ev(events, "ball_out", ta, ea, m, *m.ball[ea])
            continue
        if any(j in sp_frames for j in range(ea, sb + 1)) and sb - ea > 2 * m.fps:
            continue  # hubo balón parado entre medias: no es pérdida en juego
        p0, p1 = m.ball[ea], m.ball[sb]
        dist = float(np.hypot(*(p1 - p0)))
        if ta == tb:
            if a[0] != b[0] and dist >= cfg.min_pass_distance_m:
                gain = nx(p1[0], ta, sb) - nx(p0[0], ta, ea)
                _ev(events, "pass", ta, ea, m, *p0, end_x=round(float(p1[0]), 2), end_y=round(float(p1[1]), 2),
                    outcome="completado", progressive=bool(gain >= 10), length=round(dist, 1),
                    into_final_third=bool(nx(p0[0], ta, ea) < cfg.third_2 <= nx(p1[0], ta, sb)))
            continue
        # cambio de equipo
        if dist >= cfg.min_pass_distance_m and sb - ea >= 2:
            _ev(events, "pass", ta, ea, m, *p0, end_x=round(float(p1[0]), 2), end_y=round(float(p1[1]), 2),
                outcome="fallado", progressive=False, length=round(dist, 1), into_final_third=False)
            sub_l, sub_r = "pase", "intercepcion"
        else:
            sub_l, sub_r = "duelo", "robo"
        _ev(events, "loss", ta, sb, m, *p0, subtype=sub_l)
        _ev(events, "recovery", tb, sb, m, *p1, subtype=sub_r)

    # --- conducciones progresivas y regates ---
    win = int(cfg.dribble_window_s * m.fps)
    for k, (ptid, pteam, s, e) in enumerate(touches):
        if e - s < 3:
            continue
        gain = nx(m.ball[e, 0], pteam, e) - nx(m.ball[s, 0], pteam, s)
        if gain >= 10:
            _ev(events, "carry", pteam, s, m, *m.ball[s], end_x=round(float(m.ball[e, 0]), 2),
                end_y=round(float(m.ball[e, 1]), 2), progressive=True, length=round(float(gain), 1))
        i = s
        while i <= e:
            p = m.players[i]
            me = p[p[:, 0] == ptid]
            opp = p[p[:, 1] == 1 - pteam]
            if not len(me) or not len(opp):
                i += 1; continue
            d = np.hypot(opp[:, 2] - me[0, 2], opp[:, 3] - me[0, 3])
            j = int(d.argmin())
            if d[j] < 1.5 and nx(opp[j, 2], pteam, i) >= nx(me[0, 2], pteam, i) - 0.5:
                otid = opp[j, 0]
                result = None
                for q in range(i + 1, min(e, i + win) + 1):
                    pq = m.players[q]
                    a_, o_ = pq[pq[:, 0] == ptid], pq[pq[:, 0] == otid]
                    if len(a_) and len(o_) and nx(o_[0, 2], pteam, q) < nx(a_[0, 2], pteam, q) - 1.0:
                        result = "exitoso"; break
                if result is None and e < i + win and k + 1 < len(touches) and touches[k + 1][1] != pteam:
                    result = "fallido"
                if result:
                    _ev(events, "dribble", pteam, i, m, *me[0, 2:4], outcome=result)
                    i += win
                    continue
            i += 1

    # --- tiros ---
    speed = np.hypot(v[:, 0], v[:, 1])
    last_shot_t = -1e9
    for i in range(m.T):
        if np.isnan(speed[i]) or speed[i] < cfg.shot_min_speed_ms or m.t[i] - last_shot_t < 2.0:
            continue
        # equipo del último control reciente
        back = range(i, max(-1, i - int(2 * m.fps)), -1)
        jb = next((j for j in back if team[j] >= 0), -1)
        if jb < 0:
            continue
        shooter, shooter_tid = team[jb], tid[jb]
        x, y = m.ball[i]
        gx = m.L if m.dir[i, shooter] > 0 else 0.0
        vx, vy = v[i]
        if (gx - x) * vx <= 0:
            continue
        dist_goal = abs(gx - x)
        if np.hypot(dist_goal, y - m.W / 2) > cfg.shot_max_distance_m:
            continue
        tc = (gx - x) / vx
        y_cross = y + vy * tc
        if abs(y_cross - m.W / 2) > 12:
            continue
        # si el siguiente control (≤1,5 s) es de un compañero, era un pase/centro, no un tiro
        fwd = range(i + 1, min(m.T, i + int(1.5 * m.fps)))
        nxt = next((team[j] for j in fwd if team[j] >= 0 and tid[j] != shooter_tid), -1)
        if nxt == shooter:
            continue
        on_target = abs(y_cross - m.W / 2) <= 3.66 + 0.3
        pen = any(e["type"] == "set_piece" and e["subtype"] == "penalty" and abs(e["t"] - m.t[i]) < 1.5
                  for e in events)
        _ev(events, "shot", shooter, i, m, x, y, on_target=bool(on_target),
            xg=xg(dist_goal, abs(y - m.W / 2), pen), speed=round(float(speed[i]), 1))
        last_shot_t = m.t[i]

    # posible gol: último tiro a puerta antes de un saque de centro del rival (≤ 2 min)
    kickoffs = [e for e in events if e["type"] == "set_piece" and e["subtype"] == "kick_off"]
    shots = [e for e in events if e["type"] == "shot"]
    for k in kickoffs:
        prev = [e for e in shots if 0 < k["t"] - e["t"] < 120 and e["team"] != k["team"]]
        if prev and prev[-1]["on_target"]:
            prev[-1]["possible_goal"] = True

    events.sort(key=lambda e: e["t"])
    for n, e in enumerate(events):
        e["id"] = f"e{n}"
    return events, pos, touches, oop
