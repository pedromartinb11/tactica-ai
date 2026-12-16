"""API REST + servidor de la web.

Arranque:  uvicorn tactica.api:app --host 0.0.0.0 --port 8000
Variables: TACTICA_DATA (carpeta de datos), TACTICA_EMBEDDED_WORKER=0 para usar un worker aparte.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import cv2
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db
from .analytics.engine import analyze, summarize
from .config import AnalysisConfig
from .media import cut_clip, make_reel
from .pitch import homography_from_points, landmarks

WEB = Path(__file__).parent / "web"
app = FastAPI(title="TácticaAI", version="1.0")
db.init()

if os.environ.get("TACTICA_EMBEDDED_WORKER", "1") == "1":
    from .worker import start_background
    start_background()

# registro de errores en memoria para la página de diagnóstico
import collections
import logging
import traceback as _tb

_LOG = collections.deque(maxlen=200)


class _RingHandler(logging.Handler):
    def emit(self, record):
        try:
            _LOG.append(f"{time.strftime('%H:%M:%S')} {record.levelname} {record.name}: {self.format(record)}"[:3000])
        except Exception:
            pass


_rh = _RingHandler(logging.WARNING)
logging.getLogger().addHandler(_rh)
logging.getLogger("tactica").setLevel(logging.INFO)
logging.getLogger("tactica").addHandler(logging.NullHandler())


@app.middleware("http")
async def _log_errors(request: Request, call_next):
    try:
        resp = await call_next(request)
    except Exception:
        _LOG.append(f"{time.strftime('%H:%M:%S')} ERROR {request.method} {request.url.path}: {_tb.format_exc()[-2500:]}")
        raise
    if resp.status_code >= 500:
        _LOG.append(f"{time.strftime('%H:%M:%S')} ERROR {request.method} {request.url.path} → {resp.status_code}")
    return resp


EVENT_TYPES = {"pass", "shot", "goal", "loss", "recovery", "foul", "set_piece", "dribble", "carry", "ball_out",
               "card", "save", "note"}


# ---------------- autenticación ----------------
def current_user(authorization: str | None = Header(None), x_tactica_token: str | None = Header(None),
                 token: str | None = Query(None), tt: str | None = Query(None)):
    # el proxy de Colab usa la cabecera Authorization para su propio acceso: se prueban todas las vías
    u = None
    # «tt» en la URL: el proxy de Colab se queda el parámetro «token» para sí
    for tok in (x_tactica_token, tt, token, (authorization or "").removeprefix("Bearer ").strip()):
        if tok:
            u = db.user_by_token(tok)
            if u:
                break
    if not u:
        raise HTTPException(401, "Sesión no válida")
    return dict(u)


class Register(BaseModel):
    club: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=120)
    password: str = Field(min_length=8, max_length=200)
    name: str = ""


class Login(BaseModel):
    email: str
    password: str


@app.post("/api/auth/register")
def register(r: Register):
    if "@" not in r.email:
        raise HTTPException(400, "Email no válido")
    try:
        db.create_user(r.club, r.email, r.password, r.name)
    except Exception:
        raise HTTPException(409, "Ese email ya está registrado")
    return {"token": db.login(r.email, r.password)}


@app.post("/api/auth/login")
def do_login(r: Login):
    tok = db.login(r.email, r.password)
    if not tok:
        raise HTTPException(401, "Email o contraseña incorrectos")
    return {"token": tok}


@app.get("/api/diag")
def diag(u=Depends(current_user)):
    """Estado del servidor para diagnosticar problemas sin acceso a Colab."""
    from .config import VisionConfig
    v = VisionConfig()
    info = {"python_ok": True}
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "SIN GPU"
    except Exception as e:
        info["gpu"] = f"error: {e}"
    env = {k: os.environ.get(k) for k in ("TACTICA_WEIGHTS", "TACTICA_BALL_WEIGHTS", "TACTICA_PITCH_WEIGHTS",
                                          "TACTICA_PNL_DIR", "TACTICA_DATA", "TACTICA_IMPORT_DIR")}
    models = {k: (os.path.exists(p_), round(os.path.getsize(p_) / 1e6, 1) if os.path.exists(p_) else None)
              for k, p_ in env.items() if p_ and k.endswith("WEIGHTS")}
    try:
        pm = _pitch_model()
        info["pitch_model"] = type(pm).__name__ if pm else "ninguno"
    except Exception as e:
        info["pitch_model"] = f"error al cargar: {e}"
    ms = [{k: m_[k] for k in ("id", "title", "status", "progress", "message", "duration")}
          for m_ in db.list_matches(u["club_id"])]
    return {"servidor": info, "variables": env, "modelos (existe, MB)": models, "detector": v.weights,
            "partidos": ms, "ultimos_errores": list(_LOG)[-40:]}


@app.get("/api/me")
def me(u=Depends(current_user)):
    return u


# ---------------- partidos ----------------
def _match(mid: int, u) -> dict:
    m = db.get_match(mid, u["club_id"])
    if not m:
        raise HTTPException(404, "Partido no encontrado")
    return m


def _public(m: dict) -> dict:
    out = {k: m[k] for k in ("id", "title", "match_date", "status", "progress", "message", "duration", "my_team")}
    out["team_names"] = json.loads(m["team_names"] or "[]")
    out["calibration"] = json.loads(m["calibration"]) if m["calibration"] else None
    out["config"] = json.loads(m["config"] or "{}")
    out["video_url"] = f"/api/matches/{m['id']}/video"
    out["has_video"] = bool(m["video_name"])
    out["stale_s"] = round(time.time() - (m.get("updated") or time.time()))
    return out


@app.get("/api/matches")
def matches(u=Depends(current_user)):
    return db.list_matches(u["club_id"])


@app.post("/api/matches")
async def upload(title: str = Form(...), match_date: str = Form(""), camera_mode: str = Form("fixed"),
                 pitch_length: float = Form(105.0), pitch_width: float = Form(68.0),
                 file: UploadFile = File(...), u=Depends(current_user)):
    ext = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if ext not in (".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mts"):
        raise HTTPException(400, "Formato de vídeo no soportado")
    cfg = AnalysisConfig()
    cfg.vision.camera_mode = "moving" if camera_mode == "moving" else "fixed"
    cfg.pitch.length, cfg.pitch.width = pitch_length, pitch_width
    mid = db.create_match(u["club_id"], title, match_date, "video" + ext, cfg.to_dict())
    dst = db.match_dir(mid) / ("video" + ext)
    with dst.open("wb") as f:
        while chunk := await file.read(8 * 1024 * 1024):  # en bloques: vídeos de varios GB
            f.write(chunk)
    try:
        from .vision.tracking import video_info
        info = video_info(str(dst))
        db.update_match(mid, duration=info["duration"])
    except Exception:
        db.delete_match(mid)
        raise HTTPException(400, "No se puede leer el vídeo")
    return _public(db.get_match(mid))


IMPORT_DIR = os.environ.get("TACTICA_IMPORT_DIR")
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mts")


@app.get("/api/imports")
def imports(u=Depends(current_user)):
    """Vídeos disponibles en la carpeta de importación (p. ej. Google Drive en Colab).

    Sirve para vídeos de varios GB: se copian a Drive y no pasan por el navegador.
    """
    if not IMPORT_DIR or not Path(IMPORT_DIR).is_dir():
        return {"enabled": False, "files": []}
    files = sorted(p for p in Path(IMPORT_DIR).iterdir() if p.suffix.lower() in VIDEO_EXT)
    return {"enabled": True, "dir": IMPORT_DIR,
            "files": [{"name": p.name, "size_mb": round(p.stat().st_size / 1e6)} for p in files]}


class ImportReq(BaseModel):
    filename: str
    title: str
    match_date: str = ""
    camera_mode: str = "fixed"
    pitch_length: float = 105.0
    pitch_width: float = 68.0


@app.post("/api/matches/import")
def import_video(r: ImportReq, u=Depends(current_user)):
    if not IMPORT_DIR:
        raise HTTPException(400, "Importación desactivada")
    src = (Path(IMPORT_DIR) / r.filename).resolve()
    if src.parent != Path(IMPORT_DIR).resolve() or not src.is_file() or src.suffix.lower() not in VIDEO_EXT:
        raise HTTPException(400, "Fichero no válido")
    cfg = AnalysisConfig()
    cfg.vision.camera_mode = "moving" if r.camera_mode == "moving" else "fixed"
    cfg.pitch.length, cfg.pitch.width = r.pitch_length, r.pitch_width
    # se guarda la ruta absoluta: el vídeo se lee directamente de la carpeta, sin copiar gigas
    # (en Google Drive los enlaces simbólicos no funcionan y copiar 3 GB tarda y gasta espacio)
    mid = db.create_match(u["club_id"], r.title, r.match_date, str(src), cfg.to_dict())
    dst = src
    from .vision.tracking import video_info
    try:
        db.update_match(mid, duration=video_info(str(dst))["duration"])
    except Exception:
        db.delete_match(mid)
        raise HTTPException(400, "No se puede leer el vídeo")
    return _public(db.get_match(mid))


class LiveReq(BaseModel):
    title: str
    url: str = Field(min_length=8)
    match_date: str = ""
    pitch_length: float = 105.0
    pitch_width: float = 68.0


@app.post("/api/matches/live")
def start_live(r: LiveReq, u=Depends(current_user)):
    """Partido en directo desde una emisión (RTMP, HLS .m3u8 o enlace de YouTube en directo)."""
    if not r.url.startswith(("rtmp://", "rtmps://", "http://", "https://", "srt://")):
        raise HTTPException(400, "Enlace de emisión no válido")
    cfg = AnalysisConfig()
    cfg.vision.camera_mode = "moving"
    cfg.pitch.length, cfg.pitch.width = r.pitch_length, r.pitch_width
    d = cfg.to_dict()
    d["live"] = {"url": r.url}
    mid = db.create_match(u["club_id"], r.title, r.match_date, "", d)
    db.update_match(mid, status="queued", message="Conectando con el directo…")
    return _public(db.get_match(mid))


@app.post("/api/matches/{mid}/stop")
def stop_live(mid: int, u=Depends(current_user)):
    m = _match(mid, u)
    if m["status"] != "live":
        raise HTTPException(409, "Este partido no está en directo")
    db.update_match(mid, status="stopping", message="Parando el directo…")
    return {"ok": True}


@app.post("/api/matches/demo")
def demo(u=Depends(current_user)):
    """Partido sintético para enseñar la app sin vídeo real."""
    from .simulate import demo_match
    cfg = AnalysisConfig()
    mid = db.create_match(u["club_id"], "Partido de demostración", time.strftime("%Y-%m-%d"), "", cfg.to_dict())
    d = db.match_dir(mid)
    tracking = demo_match()
    db.save_json(d / "tracking.json.gz", tracking)
    base = analyze(tracking, cfg)
    db.save_json(d / "base.json.gz", base)
    db.save_json(d / "events.json.gz", base["auto_events"])
    db.update_match(mid, status="done", progress=1, duration=tracking["meta"]["duration"],
                    message="Demo sin vídeo: explora estadísticas, mapas, fases y la vista 2D",
                    team_names=["Local", "Visitante"], my_team=0)
    return _public(db.get_match(mid))


@app.get("/api/matches/{mid}")
def match(mid: int, u=Depends(current_user)):
    return _public(_match(mid, u))


@app.delete("/api/matches/{mid}")
def remove(mid: int, u=Depends(current_user)):
    _match(mid, u)
    db.delete_match(mid)
    return {"ok": True}


def _video_path(m: dict) -> Path:
    d = db.match_dir(m["id"])
    if (d / "web.mp4").exists():
        return d / "web.mp4"
    if not m["video_name"] or not (d / m["video_name"]).exists():
        raise HTTPException(404, "Este partido no tiene vídeo")
    return d / m["video_name"]


@app.get("/api/matches/{mid}/video")
def video(mid: int, u=Depends(current_user)):
    return FileResponse(_video_path(_match(mid, u)), media_type="video/mp4")


@app.get("/api/matches/{mid}/frame")
def frame(mid: int, t: float = 0.0, u=Depends(current_user)):
    from .vision.tracking import read_frame
    m = _match(mid, u)
    img = read_frame(str(db.match_dir(mid) / m["video_name"]), t)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(buf.tobytes(), media_type="image/jpeg",
                    headers={"X-Width": str(img.shape[1]), "X-Height": str(img.shape[0])})


@app.get("/api/landmarks")
def get_landmarks(length: float = 105.0, width: float = 68.0):
    return landmarks(length, width)


class CalibPoint(BaseModel):
    img: list[float]
    landmark: str | None = None   # punto conocido
    line: str | None = None       # o un punto cualquiera sobre una línea conocida


class Calibration(BaseModel):
    t: float
    points: list[CalibPoint]


def _keyframes(cal: dict | None) -> list[dict]:
    """Calibración guardada como lista de fotogramas clave (compatible con el formato antiguo)."""
    if not cal:
        return []
    if "keyframes" in cal:
        return cal["keyframes"]
    return [cal] if cal.get("image_points") else []


def _fit_kf(items: list[dict], L: float, W: float, t: float, estimate: bool = True) -> dict:
    from .calibration import fit
    r = fit(items, L, W, estimate_dims=estimate)
    return {"t": round(t, 2), "items": items, "H": r["H"].tolist(), "error_m": r["error_m"], "spread": r["spread"],
            "L_est": r["L"], "W_est": r["W"], "n": len(items)}


def _kf_summary(kfs):
    return [{"t": k["t"], "n": k.get("n", len(k.get("landmarks", []))), "error_m": k.get("error_m")} for k in kfs]


@app.post("/api/matches/{mid}/calibration")
def calibrate(mid: int, c: Calibration, u=Depends(current_user)):
    """Guarda (o sustituye) la calibración de UN fotograma clave, con puntos y clics sobre líneas.
    Con cámara que gira se calibran varios (uno por zona). También estima las medidas reales del campo."""
    import numpy as np
    from .calibration import LINES
    from .pitch import pitch_polylines, project_polylines
    m = _match(mid, u)
    cfg = AnalysisConfig.from_dict(json.loads(m["config"]))
    L, W = cfg.pitch.length, cfg.pitch.width
    lm = landmarks(L, W)
    items = []
    for p in c.points:
        if p.landmark and p.landmark in lm:
            items.append({"img": p.img, "landmark": p.landmark})
        elif p.line and p.line in LINES:
            items.append({"img": p.img, "line": p.line})
        else:
            raise HTTPException(400, "Punto o línea desconocidos")
    try:
        kf = _fit_kf(items, L, W, c.t)
    except ValueError as e:
        raise HTTPException(400, f"Calibración no válida: {e}")
    warning = None
    if kf["spread"] < 0.06:
        warning = ("Los clics están muy juntos: fuera de esa zona las líneas saldrán torcidas. Marca también la "
                   "banda cercana (con clics sobre la línea) y la línea de medio campo o el área.")
    kfs = [k for k in _keyframes(json.loads(m["calibration"]) if m["calibration"] else None) if abs(k["t"] - c.t) > 0.5]
    kfs = sorted(kfs + [kf], key=lambda k: k["t"])
    db.update_match(mid, calibration={"keyframes": kfs})
    err = kf["error_m"]
    quality = "buena" if err < 1 else ("aceptable" if err < 2.5 else "mala")
    if warning and quality == "buena":
        quality = "dudosa"
    H = np.array(kf["H"])
    suggestion = None
    plausible = 85 <= kf["L_est"] <= 112 and 45 <= kf["W_est"] <= 78 and err < 1.5
    if plausible and (abs(kf["L_est"] - L) > 1.5 or abs(kf["W_est"] - W) > 1.5):
        suggestion = {"L": kf["L_est"], "W": kf["W_est"]}
    Ld, Wd = (kf["L_est"], kf["W_est"])
    ref = [lm[i["landmark"]] for i in items if i.get("landmark")]
    lines = project_polylines(H, pitch_polylines(Ld, Wd), ref)
    return {"error_m": err, "quality": quality, "lines": lines, "warning": warning, "dims_suggestion": suggestion,
            "keyframes": _kf_summary(kfs)}


class Dims(BaseModel):
    L: float = Field(ge=40, le=130)
    W: float = Field(ge=25, le=100)


@app.post("/api/matches/{mid}/pitchdims")
def set_pitch_dims(mid: int, d: Dims, u=Depends(current_user)):
    """Cambia las medidas del campo y recalcula todos los fotogramas calibrados con ellas."""
    m = _match(mid, u)
    cfg = json.loads(m["config"])
    cfg["pitch"]["length"], cfg["pitch"]["width"] = round(d.L, 1), round(d.W, 1)
    kfs = []
    for k in _keyframes(json.loads(m["calibration"]) if m["calibration"] else None):
        if k.get("items"):
            try:
                kfs.append(_fit_kf(k["items"], d.L, d.W, k["t"], estimate=False))
            except ValueError:
                pass
    db.update_match(mid, config=cfg, calibration={"keyframes": kfs} if kfs else None)
    return {"ok": True, "keyframes": _kf_summary(kfs)}


@app.get("/api/calib_lines")
def calib_lines():
    from .calibration import LINES
    return LINES


class KfDel(BaseModel):
    t: float


@app.post("/api/matches/{mid}/calibration/delete")
def calibration_delete(mid: int, r: KfDel, u=Depends(current_user)):
    m = _match(mid, u)
    kfs = [k for k in _keyframes(json.loads(m["calibration"]) if m["calibration"] else None) if abs(k["t"] - r.t) > 0.5]
    db.update_match(mid, calibration={"keyframes": kfs} if kfs else None)
    return {"keyframes": _kf_summary(kfs)}


_PITCH_MODEL = {}


def _pitch_model():
    if "m" not in _PITCH_MODEL:
        from .config import VisionConfig
        from .vision.pitch_mapper import make_pitch_model
        _PITCH_MODEL["m"] = make_pitch_model(VisionConfig().resolve())
    return _PITCH_MODEL["m"]


@app.get("/api/pitchmodel")
def pitch_model_status(u=Depends(current_user)):
    w = os.environ.get("TACTICA_PITCH_WEIGHTS")
    pnl = os.environ.get("TACTICA_PNL_DIR")
    return {"available": bool((w and os.path.exists(w)) or (pnl and os.path.exists(os.path.join(pnl, "SV_kp"))))}


@app.get("/api/matches/{mid}/autocalib")
def autocalib(mid: int, t: float = 0.0, u=Depends(current_user)):
    """Detecta el campo en el fotograma `t` con el modelo de puntos clave y devuelve las líneas."""
    import numpy as np
    from .pitch import project
    from .vision.pitch_mapper import homography_from_correspondences
    from .vision.tracking import read_frame
    m = _match(mid, u)
    model = _pitch_model()
    if model is None:
        raise HTTPException(409, "No hay modelo del campo: entrénalo en Colab (celda «Modelo del campo»)")
    cfg = AnalysisConfig.from_dict(json.loads(m["config"]))
    L, W = cfg.pitch.length, cfg.pitch.width
    img = read_frame(str(db.match_dir(mid) / m["video_name"]), t)
    src, dst = model.correspondences(img, L, W)
    res = homography_from_correspondences(src, dst, img.shape, L, W)
    if res is None:
        n = len(src)
        return {"ok": False, "points": n, "message": f"Solo se reconocen {n} puntos fiables del campo en este fotograma"}
    H, n, err = res
    from .pitch import pitch_polylines, project_polylines
    return {"ok": True, "points": n, "error_m": round(err, 2), "lines": project_polylines(H, pitch_polylines(L, W), dst)}


class StartReq(BaseModel):
    camera_mode: str | None = None
    pitch_length: float | None = None
    pitch_width: float | None = None
    start: float | None = None
    end: float | None = None
    analysis_fps: float | None = None


@app.post("/api/matches/{mid}/start")
def start(mid: int, r: StartReq, u=Depends(current_user)):
    m = _match(mid, u)
    if m["status"] in ("queued", "processing"):
        raise HTTPException(409, "El análisis ya está en marcha")
    cfg = json.loads(m["config"])
    if r.camera_mode in ("fixed", "moving"):
        cfg["vision"]["camera_mode"] = r.camera_mode
    if r.pitch_length:
        cfg["pitch"]["length"] = r.pitch_length
    if r.pitch_width:
        cfg["pitch"]["width"] = r.pitch_width
    if r.analysis_fps:
        cfg["vision"]["analysis_fps"] = max(2.0, min(25.0, r.analysis_fps))
    cfg["range"] = {"start": r.start or 0.0, "end": r.end}
    db.update_match(mid, config=cfg, status="queued", progress=0, message="En cola")
    return {"ok": True}


# ---------------- resultados y edición ----------------
def _load(mid: int):
    d = db.match_dir(mid)
    if not (d / "base.json.gz").exists():
        raise HTTPException(409, "El partido aún no está analizado")
    return db.load_json(d / "base.json.gz"), db.load_json(d / "events.json.gz")


@app.get("/api/matches/{mid}/result")
def result(mid: int, u=Depends(current_user)):
    m = _match(mid, u)
    base, events = _load(mid)
    r = summarize(base, events, json.loads(m["team_names"]))
    r["my_team"] = m["my_team"]
    r["has_video"] = bool(m["video_name"])
    r["live"] = m["status"] in ("live", "stopping")
    return JSONResponse(r)


class Teams(BaseModel):
    names: list[str] = Field(min_length=2, max_length=2)
    my_team: int | None = None


@app.put("/api/matches/{mid}/teams")
def teams(mid: int, t: Teams, u=Depends(current_user)):
    _match(mid, u)
    db.update_match(mid, team_names=[n.strip()[:40] or f"Equipo {i+1}" for i, n in enumerate(t.names)],
                    my_team=t.my_team if t.my_team in (0, 1) else None)
    return {"ok": True}


class EventIn(BaseModel):
    type: str
    team: int
    t: float
    x: float | None = None
    y: float | None = None
    subtype: str | None = None
    outcome: str | None = None
    on_target: bool | None = None
    note: str | None = None


def _save_events(mid, events):
    db.save_json(db.match_dir(mid) / "events.json.gz", events)


@app.post("/api/matches/{mid}/events")
def add_event(mid: int, e: EventIn, u=Depends(current_user)):
    _match(mid, u)
    if e.type not in EVENT_TYPES or e.team not in (0, 1):
        raise HTTPException(400, "Evento no válido")
    base, events = _load(mid)
    L, W = base["meta"]["pitch"]["length"], base["meta"]["pitch"]["width"]
    ev = {k: v for k, v in e.model_dump().items() if v is not None}
    ev.setdefault("x", L / 2); ev.setdefault("y", W / 2)
    ev.update({"id": "m" + uuid.uuid4().hex[:8], "auto": False, "by": u["email"]})
    events.append(ev)
    _save_events(mid, events)
    return ev


@app.put("/api/matches/{mid}/events/{eid}")
def edit_event(mid: int, eid: str, e: EventIn, u=Depends(current_user)):
    _match(mid, u)
    base, events = _load(mid)
    for i, old in enumerate(events):
        if old.get("id") == eid:
            new = {**old, **{k: v for k, v in e.model_dump().items() if v is not None}, "edited": True}
            if new["type"] not in EVENT_TYPES or new["team"] not in (0, 1):
                raise HTTPException(400, "Evento no válido")
            events[i] = new
            _save_events(mid, events)
            return new
    raise HTTPException(404, "Evento no encontrado")


@app.delete("/api/matches/{mid}/events/{eid}")
def delete_event(mid: int, eid: str, u=Depends(current_user)):
    _match(mid, u)
    _, events = _load(mid)
    n = len(events)
    events = [e for e in events if e.get("id") != eid]
    if len(events) == n:
        raise HTTPException(404, "Evento no encontrado")
    _save_events(mid, events)
    return {"ok": True}


@app.post("/api/matches/{mid}/events/reset")
def reset_events(mid: int, u=Depends(current_user)):
    _match(mid, u)
    base, _ = _load(mid)
    _save_events(mid, base["auto_events"])
    return {"ok": True}


@app.get("/api/matches/{mid}/tracking")
def tracking_window(mid: int, t0: float, t1: float, u=Depends(current_user)):
    """Posiciones para la vista 2D sincronizada con el vídeo (máx. 60 s por petición)."""
    _match(mid, u)
    t1 = min(t1, t0 + 60)
    tr = db.load_json(db.match_dir(mid) / "tracking.json.gz")
    return [f for f in tr["frames"] if t0 <= f["t"] <= t1]


# ---------------- clips ----------------
@app.get("/api/matches/{mid}/clip")
def clip(mid: int, start: float, end: float, name: str = "jugada", u=Depends(current_user)):
    m = _match(mid, u)
    if end <= start or end - start > 180:
        raise HTTPException(400, "Clip no válido (máx. 3 min)")
    src = _video_path(m)
    cache = db.match_dir(mid) / "clips"
    cache.mkdir(exist_ok=True)
    out = cache / f"{start:.1f}_{end:.1f}.mp4"
    if not out.exists():
        cut_clip(str(src), str(out), start, end)
    safe = "".join(ch for ch in name if ch.isalnum() or ch in " _-")[:60] or "jugada"
    return FileResponse(out, media_type="video/mp4", filename=f"{safe}.mp4")


class Reel(BaseModel):
    title: str = "compilacion"
    clips: list[tuple[float, float, str]] = Field(min_length=1, max_length=60)


@app.post("/api/matches/{mid}/reel")
def reel(mid: int, r: Reel, u=Depends(current_user)):
    m = _match(mid, u)
    src = _video_path(m)
    key = hashlib.md5(json.dumps(r.clips).encode()).hexdigest()[:10]
    cache = db.match_dir(mid) / "clips"
    cache.mkdir(exist_ok=True)
    out = cache / f"reel_{key}.mp4"
    if not out.exists():
        make_reel(str(src), str(out), [(max(0, s), e, lbl) for s, e, lbl in r.clips if e > s])
    safe = "".join(ch for ch in r.title if ch.isalnum() or ch in " _-")[:60] or "compilacion"
    return FileResponse(out, media_type="video/mp4", filename=f"{safe}.mp4")


# ---------------- web ----------------
@app.get("/", response_class=HTMLResponse)
def index():
    return (WEB / "index.html").read_text(encoding="utf-8")


app.mount("/static", StaticFiles(directory=WEB), name="static")
