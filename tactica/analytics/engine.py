"""Orquestador del motor analítico.

`analyze()` hace el trabajo pesado una vez (posesión, eventos automáticos, fases).
`summarize()` es barato y se repite cada vez que el analista corrige eventos o
renombra equipos: recalcula estadísticas, zonas, resultados de jugadas y debilidades.
"""
from __future__ import annotations

import numpy as np

from ..config import AnalysisConfig, TacticalConfig
from .common import PHASES, Match
from .events import detect_events
from .insights import generate
from .phases import frame_phases, possession_chains, segment_outcome, segments
from .prepare import prepare
from .report import build as build_report
from .stats import heatmaps, norm_event, team_stats, zone_maps


def _dir_changes(m: Match):
    ch = [[round(float(m.t[0]), 2), int(m.dir[0, 0])]] if m.T else []
    for i in range(1, m.T):
        if m.dir[i, 0] != m.dir[i - 1, 0]:
            ch.append([round(float(m.t[i]), 2), int(m.dir[i, 0])])
    return ch


def make_dir_at(changes):
    ts = [c[0] for c in changes]

    def dir_at(t: float, team: int) -> int:
        if not changes:
            return 1 if team == 0 else -1
        j = max(0, int(np.searchsorted(ts, t, side="right")) - 1)
        d0 = changes[j][1]
        return d0 if team == 0 else -d0
    return dir_at


def analyze(tracking: dict, cfg: AnalysisConfig, progress=None) -> dict:
    progress = progress or (lambda f, msg: None)
    tc = cfg.tactical
    progress(0.92, "Limpiando trayectoria del balón y orientando equipos")
    m = prepare(tracking)
    progress(0.94, "Detectando posesión y eventos")
    events, pos, touches, oop = detect_events(m, tc)
    progress(0.96, "Clasificando fases de juego")
    chains = possession_chains(m, pos, events, oop)
    ph, shp = frame_phases(m, pos, chains, tc)
    segs = segments(m, ph, events, tc)
    for s in segs:
        s.pop("outcome", None)
    dt = 1.0 / m.fps
    # forma media por fase (no depende de los eventos)
    shape = {}
    for k in (0, 1):
        shape[k] = {}
        for pid, name in enumerate(PHASES):
            mask = ph[:, k] == pid
            if mask.any():
                sh = shp[mask, k]
                f = lambda a: (round(float(np.nanmean(a)), 1) if np.isfinite(a).any() else None)
                shape[k][name] = {"seconds": round(float(mask.sum() * dt), 1), "block_height": f(sh[:, 0]),
                                  "width": f(sh[:, 2]), "length": f(sh[:, 3])}
    # posesión por minuto (para la gráfica temporal)
    per_min = []
    if m.T:
        for mn in range(int(m.t[0] // 60), int(m.t[-1] // 60) + 1):
            mask = (m.t >= mn * 60) & (m.t < (mn + 1) * 60)
            a, b = int((pos[mask] == 0).sum()), int((pos[mask] == 1).sum())
            per_min.append([mn, round(100 * a / (a + b), 1) if a + b else None])
    known = pos >= 0
    meta = tracking["meta"]
    quality = {
        "ball_detection_rate": meta.get("ball_detection_rate"),
        "ball_known_rate": round(float((~np.isnan(m.ball[:, 0])).mean()), 3) if m.T else 0,
        "possession_known_rate": round(float(known.mean()), 3) if m.T else 0,
        "calibration_quality": meta.get("calibration_quality"),
        "avg_players_tracked": round(float(np.mean([len(p) for p in m.players])), 1) if m.T else 0,
    }
    warnings = []
    if quality["ball_known_rate"] < 0.5:
        warnings.append("El balón se ha localizado en menos de la mitad del partido: posesión, pases y pérdidas "
                        "son poco fiables. Mejora: cámara más cercana/alta, resolución 1080p o modelo de balón entrenado.")
    if meta.get("calibration_quality") in ("aproximada", "mala"):
        warnings.append("Calibración del campo aproximada: zonas y distancias son orientativas. Calibra marcando 4+ puntos.")
    if quality["avg_players_tracked"] < 14:
        warnings.append("Se detectan pocos jugadores por fotograma: la cámara no ve todo el campo o el modelo falla.")
    progress(0.98, "Calculando estadísticas")
    return {
        "meta": meta, "team_colors": tracking.get("team_colors"), "dir_changes": _dir_changes(m),
        "possession_time": [round(float((pos == 0).sum() * dt), 1), round(float((pos == 1).sum() * dt), 1)],
        "possession_per_minute": per_min, "shape": shape, "segments": segs,
        "heatmaps": heatmaps(m, pos, tc), "quality": quality, "warnings": warnings,
        "auto_events": events, "config": cfg.to_dict(),
    }


def summarize(base: dict, events: list[dict], names: list[str] | None = None) -> dict:
    cfg = AnalysisConfig.from_dict(base.get("config"))
    tc: TacticalConfig = cfg.tactical
    L, W = cfg.pitch.length, cfg.pitch.width
    names = names or ["Equipo A", "Equipo B"]
    dir_at = make_dir_at(base["dir_changes"])
    ev = sorted((norm_event(e, dir_at, L, W) for e in events if e.get("team") in (0, 1)), key=lambda e: e["t"])
    segs = [dict(s) for s in base["segments"]]
    for s in segs:
        s["outcome"] = segment_outcome(s, ev, segs)
    stats = team_stats(ev, base, tc, L, W)
    phase_sum = {}
    for k in (0, 1):
        phase_sum[k] = {}
        for name, d in base["shape"].get(k, base["shape"].get(str(k), {})).items():
            ss = [s for s in segs if s["team"] == k and s["phase"] == name]
            oc = {}
            for s in ss:
                oc[s["outcome"]] = oc.get(s["outcome"], 0) + 1
            phase_sum[k][name] = {**d, "segments": len(ss), "outcomes": oc}
    for e in ev:
        pad = (8, 3) if e["type"] == "shot" else (5, 3)
        e["clip"] = [round(max(0.0, e["t"] - pad[0]), 2), round(e["t"] + pad[1], 2)]
    insights = generate(ev, stats, phase_sum, segs, tc, L, W, names)
    report = build_report(names, stats, phase_sum, segs, ev, L, W, base.get("quality"))
    return {
        "teams": [{"name": names[k], "color": (base.get("team_colors") or [[200, 50, 50], [50, 80, 200]])[k]}
                  for k in (0, 1)],
        "stats": stats, "phases": phase_sum, "segments": segs, "events": ev,
        "zones": zone_maps(ev, tc, L, W), "insights": insights, "report": report,
        "possession_per_minute": base["possession_per_minute"], "heatmaps": base["heatmaps"],
        "quality": base["quality"], "warnings": base["warnings"], "meta": base["meta"],
    }
