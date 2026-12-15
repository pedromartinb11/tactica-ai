"""Análisis en directo: emisión (RTMP / HLS / YouTube) → tracking → estadísticas cada 30 s.

Cómo funciona:
  * Un hilo lee la emisión sin parar y se queda solo con el último fotograma (si el análisis
    va más lento que el vídeo, se saltan fotogramas en vez de acumular retraso).
  * El bucle principal analiza ~5 fotogramas por segundo con los mismos modelos que el
    análisis de partido grabado (detector, mapeo automático del campo, tracker, equipos).
  * Cada 30 s se recalcula todo el motor táctico con lo acumulado y la web se actualiza.
  * En paralelo, ffmpeg graba la emisión a disco para poder ver los clips después.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import db
from .analytics.engine import analyze
from .config import AnalysisConfig
from .pitch import project, rough_homography
from .vision.detector import Detector
from .vision.pitch_mapper import PitchMapper, make_pitch_model
from .vision.teams import OTHER, TeamClassifier
from .vision.tracker import ByteTracker
from .vision.tracking import ROLE_IDS, ROLE_NAMES


def resolve_stream(url: str) -> str:
    """Convierte un enlace de YouTube/Twitch… en la URL directa de la emisión (con yt-dlp)."""
    if any(h in url for h in ("youtube.com", "youtu.be", "twitch.tv")):
        r = subprocess.run(["yt-dlp", "-g", "-f", "best[height<=1080]", url], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0]
        raise RuntimeError("No se pudo abrir la emisión de YouTube/Twitch: " + r.stderr[-300:])
    return url


class LatestFrameReader(threading.Thread):
    def __init__(self, url: str):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(url)
        if not self.cap.isOpened():
            raise RuntimeError("No se puede abrir la emisión")
        self.lock = threading.Lock()
        self.frame, self.t, self.alive = None, 0.0, True
        self.t0 = time.time()

    def run(self):
        fails = 0
        while self.alive:
            ok, f = self.cap.read()
            if not ok:
                fails += 1
                if fails > 200:  # ~10 s sin vídeo: la emisión ha terminado
                    self.alive = False
                time.sleep(0.05)
                continue
            fails = 0
            with self.lock:
                self.frame, self.t = f, time.time() - self.t0

    def latest(self):
        with self.lock:
            return (None, 0.0) if self.frame is None else (self.frame.copy(), self.t)

    def stop(self):
        self.alive = False
        self.cap.release()


def run_live(mid: int, publish_every: float = 30.0):
    m = db.get_match(mid)
    d = db.match_dir(mid)
    conf = json.loads(m["config"] or "{}")
    cfg = AnalysisConfig.from_dict(conf)
    v = cfg.vision.resolve()
    v.analysis_fps = min(v.analysis_fps, 5.0)
    L, W = cfg.pitch.length, cfg.pitch.width
    url = resolve_stream(conf["live"]["url"])

    def status(msg, **kw):
        db.update_match(mid, message=msg, **kw)

    status("Conectando con la emisión…")
    rec = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-i", url, "-c", "copy",
                            "-movflags", "frag_keyframe+empty_moov+default_base_moof", str(d / "video.mp4")])
    db.update_match(mid, video_name="video.mp4")
    reader = LatestFrameReader(url)
    reader.start()
    det = Detector(v.weights, v.device, v.imgsz, v.conf_player, v.conf_ball, v.ball_weights, False)
    kp_model = make_pitch_model(v)
    mapper = PitchMapper(L, W, kp_model, use_motion=True) if kp_model else None
    H_fixed = None
    tracker = ByteTracker(high=max(0.45, v.conf_player), low=0.1, lost_buffer=int(v.analysis_fps * 3))
    teams = TeamClassifier(v.color_samples_per_track)
    roles = defaultdict(list)
    raw, last_ball, ball_seen = [], None, 0
    period = 1.0 / v.analysis_fps
    last_t, last_summary, k = -1.0, time.time(), 0
    status("En directo: analizando", status="live")
    try:
        while reader.alive:
            if db.get_match(mid)["status"] == "stopping":
                break
            frame, t = reader.latest()
            if frame is None or t - last_t < period:
                time.sleep(0.01)
                continue
            last_t = t
            dets = det(frame)
            if mapper:
                H, _ = mapper.update(frame, dets.boxes)
                H = H if H is not None else np.full((3, 3), np.nan)
            else:
                if H_fixed is None:
                    H_fixed = rough_homography(frame, L, W)
                H = H_fixed
            tids, boxes, cls_ids = tracker.update(dets.boxes, dets.conf, np.array([ROLE_IDS[r] for r in dets.roles], int))
            feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]] if len(boxes) else np.zeros((0, 2))
            ok_H = np.isfinite(H).all()
            pxy = project(H, feet) if ok_H else np.full((len(feet), 2), np.nan)
            inside = ((pxy[:, 0] > -3) & (pxy[:, 0] < L + 3) & (pxy[:, 1] > -3) & (pxy[:, 1] < W + 3)) \
                if len(pxy) else np.zeros(0, bool)
            rl = [ROLE_NAMES[int(c)] for c in cls_ids]
            if k % 3 == 0:
                teams.add(frame, tids[inside], boxes[inside], [r for r, i in zip(rl, inside) if i])
            players = []
            for tid, (x, y), r, ins in zip(tids, pxy, rl, inside):
                if ins:
                    roles[int(tid)].append(ROLE_IDS[r])
                    players.append([int(tid), round(float(x), 2), round(float(y), 2)])
            ball = None
            if dets.ball is not None and ok_H:
                c = np.c_[(dets.ball[:, 0] + dets.ball[:, 2]) / 2, (dets.ball[:, 1] + dets.ball[:, 3]) / 2]
                b = project(H, c)
                okb = (b[:, 0] > -2) & (b[:, 0] < L + 2) & (b[:, 1] > -2) & (b[:, 1] < W + 2)
                if okb.any():
                    cand, cf = b[okb], dets.ball[okb, 4]
                    score = cf - 0.02 * np.linalg.norm(cand - last_ball, axis=1) if last_ball is not None else cf
                    ball = last_ball = cand[int(np.argmax(score))]
                    ball_seen += 1
            raw.append({"f": k, "t": round(t, 3), "p": players,
                        "b": [round(float(ball[0]), 2), round(float(ball[1]), 2)] if ball is not None else None})
            k += 1
            if time.time() - last_summary > publish_every and len(raw) > 50:
                _publish(mid, d, raw, teams, roles, cfg, ball_seen, live=True)
                last_summary = time.time()
                status(f"En directo · minuto {t / 60:.0f} · {len(raw)} fotogramas analizados")
    finally:
        reader.stop()
        rec.terminate()
        try:
            rec.wait(10)
        except subprocess.TimeoutExpired:
            rec.kill()
    if raw:
        _publish(mid, d, raw, teams, roles, cfg, ball_seen, live=False)
    db.update_match(mid, status="done", progress=1.0, message="Directo terminado: análisis completo",
                    duration=raw[-1]["t"] if raw else 0)


def _publish(mid, d: Path, raw, teams: TeamClassifier, roles, cfg: AnalysisConfig, ball_seen: int, live: bool):
    """Recalcula equipos y motor táctico con todo lo acumulado y lo publica para la web."""
    teams.fit()
    track_team = {}
    for tid, rl in roles.items():
        role = max(set(rl), key=rl.count)
        if role == ROLE_IDS["referee"]:
            track_team[tid] = OTHER
        elif role == ROLE_IDS["goalkeeper"]:
            track_team[tid] = -2
        else:
            tm = teams.team_of(tid)
            track_team[tid] = -2 if tm == OTHER else tm
    frames = [{"f": r["f"], "t": r["t"], "b": r["b"],
               "p": [[tid, track_team.get(tid, OTHER), x, y] for tid, x, y in r["p"]]} for r in raw]
    fps = len(raw) / max(1e-3, raw[-1]["t"] - raw[0]["t"]) if len(raw) > 1 else 5.0
    tracking = {"meta": {"fps": fps, "frames": len(raw), "duration": raw[-1]["t"], "width": 0, "height": 0,
                         "analysis_fps": fps, "step": 1, "start_s": 0.0, "calibration_quality": "automática",
                         "camera_mode": "moving", "ball_detection_rate": round(ball_seen / max(1, len(raw)), 3),
                         "pitch": {"length": cfg.pitch.length, "width": cfg.pitch.width}, "live": live},
                "team_colors": teams.team_rgb, "frames": frames}
    db.save_json(d / "tracking.json.gz", tracking)
    base = analyze(tracking, cfg)
    db.save_json(d / "base.json.gz", base)
    ev = d / "events.json.gz"
    if live or not ev.exists():
        # en directo se regeneran los eventos automáticos; se conservan los añadidos a mano
        manual = [e for e in (db.load_json(ev) if ev.exists() else []) if not e.get("auto", True)]
        db.save_json(ev, base["auto_events"] + manual)


def check_live_tools() -> dict:
    return {"ffmpeg": bool(shutil.which("ffmpeg")), "yt_dlp": bool(shutil.which("yt-dlp"))}
