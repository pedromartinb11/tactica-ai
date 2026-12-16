"""Informe táctico por equipo, como el que prepararía un analista: con balón, sin balón,
transiciones y balón parado, cada apartado con qué hace bien, qué hace mal y las jugadas que lo prueban.

Todo son reglas con umbrales explícitos sobre los datos del partido (nada inventado):
cada frase lleva sus números y sus clips para validarla viendo el vídeo.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .common import LANE_NAMES, lane_edges

PHASE_SHORT = {"bloque_alto": "presión alta", "bloque_medio": "bloque medio", "bloque_bajo": "bloque bajo"}


def _b(text, clips=None):
    return {"text": text, "clips": [c for c in (clips or []) if c][:15]}


def _pct(a, b):
    return round(100 * a / b) if b else 0


def _lane(e, W):
    edges = lane_edges(W, 5)
    return min(4, max(0, int(sum(e["end_ny"] >= x for x in edges[1:-1]))))


def team_report(k, names, stats, phases, segs, events, L, W):
    o = 1 - k
    n, on = names[k], names[o]
    st, so = stats[k], stats[o]
    ph = phases.get(k, {})
    my = [e for e in events if e["team"] == k]
    rv = [e for e in events if e["team"] == o]
    seg = lambda p: [s for s in segs if s["team"] == k and s["phase"] == p]
    ok_out = ("progresa", "tiro", "gol")
    sec = {"ataque": {"good": [], "bad": [], "facts": []}, "defensa": {"good": [], "bad": [], "facts": []},
           "transiciones": {"good": [], "bad": [], "facts": []}, "abp": {"good": [], "bad": [], "facts": []}}
    A, D, T, P = sec["ataque"], sec["defensa"], sec["transiciones"], sec["abp"]

    # ------------------------------------------------------------------ con balón
    poss = st["possession_pct"]
    passes = [e for e in my if e["type"] == "pass"]
    longp = [e for e in passes if "end_x" in e and np.hypot(e["end_x"] - e["x"], e["end_y"] - e["y"]) > 30]
    direct = _pct(len(longp), len(passes))
    style = ("de posesión" if poss >= 55 else "que cede el balón" if poss <= 42 else "equilibrado en posesión")
    if passes:
        style += ", juego directo" if direct >= 25 else ", juego combinativo" if direct <= 12 else ""
    A["facts"].append(f"Equipo {style}: {poss} % de posesión, {st['passes']} pases ({st['pass_accuracy'] or '—'} % acertados), "
                      f"{direct} % de pases largos (>30 m).")
    sal = seg("salida")
    if sal:
        good = [s for s in sal if s["outcome"] in ok_out]
        bad = [s for s in sal if s["outcome"] == "perdida"]
        r = _pct(len(good), len(sal))
        A["facts"].append(f"Salida de balón: {len(sal)} salidas, {r} % supera el primer tercio, {len(bad)} acaban en pérdida.")
        if len(sal) >= 3 and r >= 65:
            A["good"].append(_b(f"Sale jugado con limpieza: {len(good)} de {len(sal)} salidas superan la primera línea de presión.",
                                [s["id"] for s in good]))
        elif len(sal) >= 3 and r < 45:
            A["bad"].append(_b(f"Le cuesta salir desde atrás: solo {len(good)} de {len(sal)} salidas progresan"
                               f"{f' y {len(bad)} terminan en pérdida' if bad else ''}.", [s["id"] for s in bad + sal]))
    own_loss = [e for e in my if e["type"] == "loss" and e["nx"] < L / 3]
    if len(own_loss) >= 3:
        A["bad"].append(_b(f"Pierde {len(own_loss)} balones en su propio tercio: regala ocasiones al rival.",
                           [e["id"] for e in own_loss]))
    con = seg("construccion")
    if con:
        prog = [s for s in con if s["outcome"] in ok_out]
        A["facts"].append(f"Construcción: {len(con)} fases, {_pct(len(prog), len(con))} % llegan a último tercio o tiro.")
    ut = seg("ultimo_tercio")
    if ut:
        sh = [s for s in ut if s["outcome"] in ("tiro", "gol")]
        A["facts"].append(f"Ataque en último tercio: {len(ut)} llegadas, {_pct(len(sh), len(ut))} % acaban en tiro.")
        if len(ut) >= 4 and _pct(len(sh), len(ut)) >= 35:
            A["good"].append(_b(f"Convierte sus llegadas en remate: {len(sh)} de {len(ut)} ataques en último tercio terminan en tiro.",
                                [s["id"] for s in sh]))
        elif len(ut) >= 5 and _pct(len(sh), len(ut)) < 15:
            A["bad"].append(_b(f"Llega pero no remata: solo {len(sh)} de {len(ut)} ataques en último tercio acaban en tiro "
                               "(falta último pase o presencia en el área).", [s["id"] for s in ut]))
    entries = [e for e in my if e["type"] == "pass" and e.get("into_final_third") and "end_ny" in e]
    if len(entries) >= 5:
        lanes = Counter(_lane(e, W) for e in entries)
        lane, cnt = lanes.most_common(1)[0]
        A["facts"].append(f"Ataca sobre todo por {LANE_NAMES[lane]} ({_pct(cnt, len(entries))} % de sus entradas al último tercio).")
    shots = [e for e in my if e["type"] == "shot"]
    if shots:
        xgps = st["xg"] / len(shots)
        A["facts"].append(f"Tiros: {st['shots']} ({st['shots_on_target']} a puerta), xG {st['xg']} ({xgps:.2f} por tiro).")
        if len(shots) >= 4 and xgps >= 0.13:
            A["good"].append(_b(f"Genera ocasiones de calidad: {xgps:.2f} xG por tiro, remata cerca de la portería.",
                                [e["id"] for e in shots]))
        elif len(shots) >= 4 and xgps < 0.07:
            A["bad"].append(_b(f"Tira mucho de lejos: {xgps:.2f} xG por tiro. Le falta pisar área.", [e["id"] for e in shots]))
    if st["shots"] >= 3 and so["shots"] and st["shots"] >= 2 * so["shots"]:
        A["good"].append(_b(f"Domina en ocasiones: {st['shots']} tiros contra {so['shots']} de {on}.", [e["id"] for e in shots]))
    if st["pass_accuracy"] is not None and st["passes"] >= 30:
        if st["pass_accuracy"] >= 80:
            A["good"].append(_b(f"Buen manejo del balón: {st['pass_accuracy']} % de pases acertados."))
        elif st["pass_accuracy"] < 65:
            A["bad"].append(_b(f"Imprecisión en el pase: {st['pass_accuracy']} % de acierto.",
                               [e["id"] for e in passes if e.get("outcome") == "fallado"]))
    if st["dribbles"] >= 4:
        r = _pct(st["dribbles_won"], st["dribbles"])
        txt = f"Regates: {st['dribbles_won']} de {st['dribbles']} ganados ({r} %)."
        ids = [e["id"] for e in my if e["type"] == "dribble"]
        if r >= 55:
            A["good"].append(_b("Desequilibra en el uno contra uno. " + txt, ids))
        elif r < 35:
            A["bad"].append(_b("Pierde muchos duelos al regatear. " + txt, ids))
        else:
            A["facts"].append(txt)

    # ------------------------------------------------------------------ sin balón
    blocks = {p: ph.get(p, {}).get("seconds", 0) for p in ("bloque_alto", "bloque_medio", "bloque_bajo")}
    tot = sum(blocks.values())
    if tot > 0:
        main = max(blocks, key=blocks.get)
        mp = ph.get(main, {})
        D["facts"].append("Sin balón: " + ", ".join(f"{PHASE_SHORT[p]} {_pct(v, tot)} %" for p, v in blocks.items() if v) +
                          f". Se defiende sobre todo en {PHASE_SHORT[main]}" +
                          (f", con el bloque a {mp['block_height']} m de su portería" if mp.get("block_height") else "") +
                          (f", {mp['length']} m de largo y {mp['width']} m de ancho" if mp.get("length") and mp.get("width") else "") + ".")
        med = ph.get("bloque_medio", {})
        if med.get("length") and med["length"] > 40:
            D["bad"].append(_b(f"Bloque medio demasiado largo ({med['length']} m entre líneas; lo normal es 30–35 m): "
                               "deja espacio entre líneas.", [s["id"] for s in seg("bloque_medio")]))
        elif med.get("length") and med["length"] <= 33 and med.get("seconds", 0) > 60:
            D["good"].append(_b(f"Bloque medio compacto ({med['length']} m entre líneas).", [s["id"] for s in seg("bloque_medio")]))
    for p in ("bloque_alto", "bloque_medio", "bloque_bajo"):
        ss = seg(p)
        if len(ss) < 3:
            continue
        rec = [s for s in ss if s["outcome"] == "recupera"]
        bad = [s for s in ss if s["outcome"] in ("tiro_concedido", "gol_concedido")]
        if _pct(len(rec), len(ss)) >= 45:
            D["good"].append(_b(f"En {PHASE_SHORT[p]} recupera mucho: {len(rec)} de {len(ss)} fases acaban en robo.",
                                [s["id"] for s in rec]))
        if len(bad) >= 2 and _pct(len(bad), len(ss)) >= 20:
            D["bad"].append(_b(f"En {PHASE_SHORT[p]} concede: {len(bad)} de {len(ss)} fases acaban en tiro de {on}.",
                               [s["id"] for s in bad]))
    if st["ppda"] is not None:
        D["facts"].append(f"PPDA {st['ppda']} (pases que deja dar al rival en su campo por cada acción defensiva; menos = presiona más).")
        if st["ppda"] < 8:
            D["good"].append(_b(f"Presión intensa: PPDA {st['ppda']}."))
        elif st["ppda"] > 15:
            D["bad"].append(_b(f"Presiona poco: PPDA {st['ppda']}, {on} juega cómodo en su campo."))
    recs = st["recoveries_by_third"]
    if sum(recs):
        D["facts"].append(f"Recuperaciones: {st['recoveries']} (propio tercio {recs[0]}, medio {recs[1]}, último {recs[2]}).")
        if sum(recs) >= 6 and _pct(recs[2], sum(recs)) >= 25:
            D["good"].append(_b(f"Roba arriba: {recs[2]} recuperaciones en campo rival.",
                                [e["id"] for e in my if e["type"] == "recovery" and e["nx"] >= 2 * L / 3]))
    rshots = [e for e in rv if e["type"] == "shot"]
    D["facts"].append(f"Concede {len(rshots)} tiros ({so['shots_on_target']} a puerta, xG en contra {so['xg']}). Faltas cometidas: {st['fouls']}.")
    r_entries = [e for e in rv if e["type"] == "pass" and e.get("into_final_third") and "end_ny" in e]
    if len(r_entries) >= 6:
        lanes = Counter(_lane(e, W) for e in r_entries)
        lane, cnt = lanes.most_common(1)[0]
        if _pct(cnt, len(r_entries)) >= 35:
            side = LANE_NAMES[4 - lane]  # el carril izquierdo del atacante es el derecho del defensor
            D["bad"].append(_b(f"{on} le ataca mucho por su {side} ({cnt} de {len(r_entries)} entradas al último tercio).",
                               [e["id"] for e in r_entries if _lane(e, W) == lane]))
    if len(rshots) <= 3 and st["shots"] > len(rshots):
        D["good"].append(_b(f"Concede muy poco: {len(rshots)} tiros de {on} en todo el tramo analizado.", [e["id"] for e in rshots]))

    # ------------------------------------------------------------------ transiciones
    tof, tdef = seg("transicion_ofensiva"), seg("transicion_defensiva")
    if tof:
        sh = [s for s in tof if s["outcome"] in ("tiro", "gol")]
        T["facts"].append(f"Tras robo: {len(tof)} transiciones ofensivas, {_pct(len(sh), len(tof))} % acaban en tiro.")
        if len(tof) >= 4 and _pct(len(sh), len(tof)) >= 20:
            T["good"].append(_b(f"Peligroso a la contra: {len(sh)} de {len(tof)} transiciones terminan en tiro.", [s["id"] for s in sh]))
        lost = [s for s in tof if s["outcome"] == "perdida"]
        if len(tof) >= 4 and _pct(len(lost), len(tof)) >= 50:
            T["bad"].append(_b(f"Tras robar, la pierde rápido: {len(lost)} de {len(tof)} transiciones acaban en pérdida.",
                               [s["id"] for s in lost]))
    if tdef:
        rec = [s for s in tdef if s["outcome"] == "recupera"]
        bad = [s for s in tdef if s["outcome"] in ("tiro_concedido", "gol_concedido")]
        T["facts"].append(f"Tras pérdida: {len(tdef)} transiciones defensivas, {_pct(len(rec), len(tdef))} % recupera, "
                          f"{_pct(len(bad), len(tdef))} % acaba en tiro rival.")
        if len(tdef) >= 4 and _pct(len(rec), len(tdef)) >= 40:
            T["good"].append(_b(f"Reacción tras pérdida: recupera en {len(rec)} de {len(tdef)} transiciones defensivas.",
                                [s["id"] for s in rec]))
        if len(bad) >= 2 and _pct(len(bad), len(tdef)) >= 15:
            T["bad"].append(_b(f"Sufre al perder el balón: {len(bad)} de {len(tdef)} transiciones defensivas acaban en tiro de {on}.",
                               [s["id"] for s in bad]))

    # ------------------------------------------------------------------ balón parado
    sp = st.get("set_pieces", {})
    spo = so.get("set_pieces", {})
    if sp or spo:
        P["facts"].append(f"A favor: {sp.get('corner', 0)} córners, {sp.get('free_kick', 0)} faltas, {sp.get('throw_in', 0)} saques de banda. "
                          f"En contra: {spo.get('corner', 0)} córners, {spo.get('free_kick', 0)} faltas.")
    abo, abd = seg("abp_ofensiva"), seg("abp_defensiva")
    if abo:
        sh = [s for s in abo if s["outcome"] in ("tiro", "gol")]
        if len(sh) >= 2:
            P["good"].append(_b(f"Saca partido al balón parado: {len(sh)} de {len(abo)} acciones a favor acaban en remate.", [s["id"] for s in sh]))
        elif len(abo) >= 5 and not sh:
            P["bad"].append(_b(f"Balón parado a favor sin peligro: {len(abo)} acciones y ningún remate.", [s["id"] for s in abo]))
    if abd:
        bad = [s for s in abd if s["outcome"] in ("tiro_concedido", "gol_concedido")]
        if len(bad) >= 2:
            P["bad"].append(_b(f"Concede remates a balón parado: {len(bad)} de {len(abd)} acciones en contra.", [s["id"] for s in bad]))
        elif len(abd) >= 4:
            P["good"].append(_b(f"Defiende bien el balón parado: {len(abd)} acciones en contra sin remate rival.", [s["id"] for s in abd]))

    kpis = [["Posesión", f"{st['possession_pct']} %", f"{so['possession_pct']} %"],
            ["Pases (acierto)", f"{st['passes']} ({st['pass_accuracy'] or '—'} %)", f"{so['passes']} ({so['pass_accuracy'] or '—'} %)"],
            ["Pases progresivos", st["progressive_passes"], so["progressive_passes"]],
            ["Entradas último tercio", st["passes_into_final_third"], so["passes_into_final_third"]],
            ["Tiros (a puerta)", f"{st['shots']} ({st['shots_on_target']})", f"{so['shots']} ({so['shots_on_target']})"],
            ["xG", st["xg"], so["xg"]],
            ["Pérdidas", st["losses"], so["losses"]], ["Recuperaciones", st["recoveries"], so["recoveries"]],
            ["Regates (ganados)", f"{st['dribbles']} ({st['dribbles_won']})", f"{so['dribbles']} ({so['dribbles_won']})"],
            ["Faltas", st["fouls"], so["fouls"]], ["Córners", st["corners"], so["corners"]],
            ["PPDA", st["ppda"] if st["ppda"] is not None else "—", so["ppda"] if so["ppda"] is not None else "—"]]
    ng, nb = sum(len(s["good"]) for s in sec.values()), sum(len(s["bad"]) for s in sec.values())
    return {"team": k, "name": n, "summary": A["facts"][0] if A["facts"] else "", "sections": sec, "kpis": kpis,
            "n_good": ng, "n_bad": nb}


def build(names, stats, phases, segs, events, L, W, quality=None) -> dict:
    rep = {"teams": [team_report(k, names, stats, phases, segs, events, L, W) for k in (0, 1)], "caveats": []}
    q = quality or {}
    if q.get("ball_known_rate") is not None and q["ball_known_rate"] < 0.6:
        rep["caveats"].append(f"El balón solo se ha localizado el {round(100 * q['ball_known_rate'])} % del tiempo: "
                              "pases, pérdidas y tiros son aproximados.")
    cq = str(q.get("calibration_quality") or "")
    if not cq or cq.startswith(("aproximada", "mala")):
        rep["caveats"].append("La calibración del campo es aproximada: alturas de bloque, zonas y carriles son orientativos.")
    rep["caveats"].append("Análisis por equipos. Los datos individuales por jugador necesitan reconocer dorsales (aún no disponible).")
    return rep
