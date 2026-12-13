"""Detección de debilidades y fortalezas con reglas explicables.

Cada conclusión lleva la evidencia numérica y los clips que la demuestran,
para que el analista la valide viendo las jugadas (nunca una caja negra).
"""
from __future__ import annotations

from collections import Counter

from ..config import TacticalConfig
from .common import LANE_NAMES, lane_edges, zone_name, zone_of


def _ins(team, kind, sev, title, detail, evidence, clips):
    return {"team": team, "kind": kind, "severity": sev, "title": title, "detail": detail,
            "evidence": evidence, "clips": clips[:12]}


def generate(events, stats, phase_sum, segs, cfg: TacticalConfig, L, W, names) -> list[dict]:
    out = []
    cols, rows = cfg.zone_cols, cfg.zone_rows
    for k in (0, 1):
        o = 1 - k
        n, on = names[k], names[o]
        st = stats[k]
        ev = [e for e in events if e["team"] == k]
        losses = [e for e in ev if e["type"] == "loss"]

        # 1. pérdidas en primer tercio
        own = [e for e in losses if e["nx"] < cfg.third_1]
        if len(own) >= 4 and len(own) / max(1, len(losses)) >= 0.15:
            out.append(_ins(k, "debilidad", "alta", f"{n} pierde balones peligrosos en salida",
                            f"{len(own)} de {len(losses)} pérdidas ({100*len(own)//len(losses)} %) en su primer tercio. "
                            "Cada una deja al rival cerca de la portería.",
                            {"perdidas_primer_tercio": len(own), "perdidas": len(losses)}, [e["id"] for e in own]))

        # 2. zona donde más pierde
        if len(losses) >= 6:
            z = Counter(zone_of(e["nx"], e["ny"], L, W, cols, rows) for e in losses)
            (c, r), cnt = z.most_common(1)[0]
            if cnt / len(losses) >= 0.2 and cnt >= 4:
                ids = [e["id"] for e in losses if zone_of(e["nx"], e["ny"], L, W, cols, rows) == (c, r)]
                out.append(_ins(k, "debilidad", "media", f"{n} concentra pérdidas en {zone_name(c, r, cols, rows)}",
                                f"{cnt} pérdidas ({100*cnt//len(losses)} %) en esa zona. Revisar apoyos y perfiles al recibir.",
                                {"zona": zone_name(c, r, cols, rows), "perdidas": cnt}, ids))

        # 3. salida de balón
        sal = [s for s in segs if s["team"] == k and s["phase"] == "salida"]
        if len(sal) >= 4:
            ok = [s for s in sal if s["outcome"] in ("progresa", "tiro", "gol")]
            bad = [s for s in sal if s["outcome"] == "perdida"]
            rate = len(ok) / len(sal)
            if rate < 0.5:
                out.append(_ins(k, "debilidad", "alta" if len(bad) >= 3 else "media",
                                f"{n} no consigue progresar en salida de balón",
                                f"Solo {len(ok)} de {len(sal)} salidas superan el primer tercio; {len(bad)} acaban en pérdida.",
                                {"salidas": len(sal), "exito_pct": round(100 * rate)}, [s["id"] for s in bad + sal]))
            elif rate >= 0.75:
                out.append(_ins(k, "fortaleza", "media", f"{n} sale con limpieza desde atrás",
                                f"{len(ok)} de {len(sal)} salidas superan el primer tercio.",
                                {"salidas": len(sal), "exito_pct": round(100 * rate)}, [s["id"] for s in ok]))

        # 4. transición defensiva
        tdef = [s for s in segs if s["team"] == k and s["phase"] == "transicion_defensiva"]
        if len(tdef) >= 4:
            bad = [s for s in tdef if s["outcome"] in ("tiro_concedido", "gol_concedido")]
            if len(bad) / len(tdef) >= 0.15 and len(bad) >= 2:
                out.append(_ins(k, "debilidad", "alta", f"{n} sufre en transición defensiva",
                                f"Tras perder el balón, {len(bad)} de {len(tdef)} transiciones acaban en tiro rival. "
                                "Revisar vigilancias y reacción tras pérdida.",
                                {"transiciones": len(tdef), "tiros_concedidos": len(bad)}, [s["id"] for s in bad]))
            rec = [s for s in tdef if s["outcome"] == "recupera"]
            if len(rec) / len(tdef) >= 0.4:
                out.append(_ins(k, "fortaleza", "media", f"{n} recupera rápido tras pérdida",
                                f"{len(rec)} de {len(tdef)} transiciones defensivas acaban en recuperación.",
                                {"recuperaciones_tras_perdida": len(rec)}, [s["id"] for s in rec]))

        # 5. transición ofensiva
        tof = [s for s in segs if s["team"] == k and s["phase"] == "transicion_ofensiva"]
        if len(tof) >= 4:
            good = [s for s in tof if s["outcome"] in ("tiro", "gol")]
            if len(good) / len(tof) >= 0.2:
                out.append(_ins(k, "fortaleza", "media", f"{n} es peligroso a la contra",
                                f"{len(good)} de {len(tof)} transiciones ofensivas terminan en tiro.",
                                {"transiciones": len(tof), "con_tiro": len(good)}, [s["id"] for s in good]))

        # 6. bloques defensivos que conceden
        for blk, label in (("bloque_bajo", "bloque bajo"), ("bloque_medio", "bloque medio"), ("bloque_alto", "presión alta")):
            ss = [s for s in segs if s["team"] == k and s["phase"] == blk]
            bad = [s for s in ss if s["outcome"] in ("tiro_concedido", "gol_concedido")]
            if len(bad) >= 3 and len(bad) / max(1, len(ss)) >= 0.2:
                out.append(_ins(k, "debilidad", "media", f"{n} concede ocasiones defendiendo en {label}",
                                f"{len(bad)} de {len(ss)} fases en {label} acaban en tiro de {on}.",
                                {"fases": len(ss), "tiros_concedidos": len(bad)}, [s["id"] for s in bad]))

        # 7. bloque largo
        med = phase_sum.get(k, {}).get("bloque_medio", {})
        if med.get("length") and med["length"] > 40:
            out.append(_ins(k, "debilidad", "media", f"{n} defiende con el bloque muy largo",
                            f"En bloque medio la distancia media entre la última línea y la primera es {med['length']} m "
                            "(lo habitual es 30–35 m). Hay espacio entre líneas.",
                            {"longitud_media_m": med["length"]},
                            [s["id"] for s in segs if s["team"] == k and s["phase"] == "bloque_medio"]))

        # 8. presión
        if st["ppda"] is not None:
            if st["ppda"] > 15:
                out.append(_ins(k, "debilidad", "baja", f"{n} presiona poco",
                                f"PPDA de {st['ppda']}: {on} da muchos pases en su campo antes de cada acción defensiva de {n}.",
                                {"ppda": st["ppda"]}, []))
            elif st["ppda"] < 8:
                out.append(_ins(k, "fortaleza", "media", f"{n} presiona con intensidad",
                                f"PPDA de {st['ppda']}: deja jugar muy poco a {on} en su campo.", {"ppda": st["ppda"]}, []))

        # 9. carril por el que le atacan
        entries = [e for e in events if e["team"] == o and e["type"] == "pass" and e.get("into_final_third")]
        if len(entries) >= 6:
            edges = lane_edges(W, 5)
            lanes = Counter(min(4, max(0, int(sum(e["end_ny"] >= x for x in edges[1:-1])))) for e in entries)
            lane, cnt = lanes.most_common(1)[0]
            if cnt / len(entries) >= 0.35:
                # el carril izquierdo del atacante es el derecho del defensor
                side = LANE_NAMES[4 - lane]
                ids = [e["id"] for e in entries if min(4, int(sum(e["end_ny"] >= x for x in edges[1:-1]))) == lane]
                out.append(_ins(k, "debilidad", "media", f"{on} ataca mucho por {'la' if side.startswith('banda') else 'el'} {side} de {n}",
                                f"{cnt} de {len(entries)} entradas al último tercio de {on} van por ahí.",
                                {"carril": side, "entradas": cnt}, ids))

        # 10. ABP defensiva
        abp = [s for s in segs if s["team"] == k and s["phase"] == "abp_defensiva"]
        bad = [s for s in abp if s["outcome"] in ("tiro_concedido", "gol_concedido")]
        if len(bad) >= 2:
            out.append(_ins(k, "debilidad", "media", f"{n} concede remates a balón parado",
                            f"{len(bad)} de {len(abp)} ABP en contra acaban en tiro.",
                            {"abp": len(abp), "tiros": len(bad)}, [s["id"] for s in bad]))

        # 11. recuperación alta
        recs = st["recoveries_by_third"]
        if sum(recs) >= 8 and recs[2] / sum(recs) >= 0.25:
            out.append(_ins(k, "fortaleza", "media", f"{n} recupera arriba",
                            f"{recs[2]} de {sum(recs)} recuperaciones en el último tercio.", {"recuperaciones_altas": recs[2]},
                            [e["id"] for e in ev if e["type"] == "recovery" and e["nx"] >= cfg.third_2]))

        # 12. precisión de pase y calidad de tiro
        if st["pass_accuracy"] is not None and st["passes"] >= 30 and st["pass_accuracy"] < 70:
            out.append(_ins(k, "debilidad", "media", f"{n} tiene poca precisión en el pase",
                            f"{st['pass_accuracy']} % de pases completados.", {"precision": st["pass_accuracy"]},
                            [e["id"] for e in ev if e["type"] == "pass" and e.get("outcome") == "fallado"]))
        if st["shots"] >= 5 and st["xg"] / st["shots"] < 0.07:
            out.append(_ins(k, "debilidad", "baja", f"{n} tira de lejos: ocasiones de poca calidad",
                            f"{st['shots']} tiros con {st['xg']} xG ({st['xg']/st['shots']:.2f} por tiro).",
                            {"tiros": st["shots"], "xg": st["xg"]}, [e["id"] for e in ev if e["type"] == "shot"]))
    order = {"alta": 0, "media": 1, "baja": 2}
    out.sort(key=lambda x: (x["kind"] != "debilidad", order[x["severity"]]))
    return out
