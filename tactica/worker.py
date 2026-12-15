"""Worker de análisis: toma partidos en cola y los procesa uno a uno (una GPU = un partido a la vez).

Uso independiente (producción, en la máquina con GPU):
    python -m tactica.worker
"""
from __future__ import annotations

import json
import logging
import threading
import time
import traceback

from . import db
from .analytics.engine import analyze
from .config import AnalysisConfig
from .media import make_web_proxy, needs_web_proxy

log = logging.getLogger("tactica.worker")


def process(mid: int):
    from .vision.tracking import run_tracking  # import diferido: torch tarda en cargar

    m = db.get_match(mid)
    d = db.match_dir(mid)
    video = str(d / m["video_name"])
    cfg = AnalysisConfig.from_dict(json.loads(m["config"] or "{}"))
    calib = json.loads(m["calibration"]) if m["calibration"] else None
    rng = json.loads(m["config"] or "{}").get("range", {})

    def progress(f, msg):
        db.update_match(mid, progress=round(f, 3), message=msg)

    if not (d / "web.mp4").exists() and needs_web_proxy(video):
        progress(0.005, "Convirtiendo el vídeo a un formato reproducible en el navegador")
        make_web_proxy(video, str(d / "web.mp4"))
    # bloques guardados en Drive: si la sesión se corta, se reanuda donde se quedó.
    # La clave cambia si cambia la calibración o la configuración (entonces se empieza de cero).
    import hashlib
    import shutil
    key = hashlib.md5(json.dumps([m["config"], m["calibration"], cfg.vision.pitch_weights]).encode()).hexdigest()[:10]
    ck = d / "bloques" / key
    ck.mkdir(parents=True, exist_ok=True)
    tracking = run_tracking(video, cfg, calib, progress, rng.get("start", 0.0), rng.get("end"), checkpoint_dir=str(ck))
    db.save_json(d / "tracking.json.gz", tracking)
    base = analyze(tracking, cfg, progress)
    db.save_json(d / "base.json.gz", base)
    db.save_json(d / "events.json.gz", base["auto_events"])
    db.update_match(mid, status="done", progress=1.0, duration=tracking["meta"]["duration"],
                    message="Análisis completado")
    shutil.rmtree(d / "bloques", ignore_errors=True)


def run_once() -> bool:
    mid = db.claim_next_job()
    if mid is None:
        return False
    try:
        log.info("Procesando partido %s", mid)
        m = db.get_match(mid)
        if json.loads(m["config"] or "{}").get("live"):
            from .live import run_live
            run_live(mid)
        else:
            process(mid)
    except Exception as e:  # el error se muestra en la web
        log.error(traceback.format_exc())
        db.update_match(mid, status="error", message=f"Error en el análisis: {e}")
    return True


def loop(poll: float = 3.0, stop: threading.Event | None = None):
    db.init()
    # partidos que quedaron a medias por un corte (Colab desconectado) vuelven a la cola
    # y se reanudan desde el último bloque de 5 min guardado
    with db.connect() as con:
        con.execute("UPDATE matches SET status='queued', message='Reanudando tras un corte…' WHERE status='processing'")
        con.execute("UPDATE matches SET status='done', message='Directo interrumpido (se conserva lo analizado)' "
                    "WHERE status IN ('live','stopping')")
    while not (stop and stop.is_set()):
        if not run_once():
            time.sleep(poll)


def start_background() -> threading.Event:
    stop = threading.Event()
    threading.Thread(target=loop, kwargs={"stop": stop}, daemon=True, name="tactica-worker").start()
    return stop


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    loop()
