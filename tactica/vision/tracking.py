"""Pasada de visión: vídeo → posiciones de jugadores y balón en metros, fotograma a fotograma."""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from collections import defaultdict
from typing import Callable

import cv2
import numpy as np

from ..config import AnalysisConfig
from ..pitch import homography_from_points, project, rough_homography
from .pitch_mapper import PitchMapper, make_pitch_model
from .detector import Detector
from .teams import OTHER, TeamClassifier
from .tracker import ByteTracker

ROLE_IDS = {"player": 0, "goalkeeper": 1, "referee": 2}
ROLE_NAMES = {v: k for k, v in ROLE_IDS.items()}


def read_frame(video_path: str, t_sec: float) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("No se pudo leer el fotograma")
    return frame


def video_info(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("No se puede abrir el vídeo")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {"fps": fps, "frames": n, "duration": n / fps if fps else 0,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


def run_tracking(video_path: str, cfg: AnalysisConfig, calibration: dict | None = None,
                 progress: Callable[[float, str], None] | None = None,
                 start_s: float = 0.0, end_s: float | None = None, checkpoint_dir: str | None = None,
                 chunk_s: float = 300.0) -> dict:
    v = cfg.vision.resolve()
    L, W = cfg.pitch.length, cfg.pitch.width
    progress = progress or (lambda f, m: None)
    info = video_info(video_path)
    fps = info["fps"]
    step = max(1, int(round(fps / v.analysis_fps)))
    eff_fps = fps / step
    first = int(start_s * fps)
    last = min(info["frames"], int(end_s * fps) if end_s else info["frames"])

    progress(0.01, f"Cargando modelo ({v.weights} en {v.device})")
    det = Detector(v.weights, v.device, v.imgsz, v.conf_player, v.conf_ball, v.ball_weights, v.ball_tiles)

    # --- calibración: automática (modelo de puntos del campo) + manual (opcional) + movimiento ---
    calib_quality = "aproximada"
    calib_err = None
    H_calib = None
    kfs = (calibration or {}).get("keyframes") or ([calibration] if calibration and calibration.get("image_points") else [])
    anchors = []
    for kf in kfs:
        if kf.get("H") is not None:  # calibración con puntos + líneas ya ajustada
            H_k, e_k = np.array(kf["H"], float), float(kf.get("error_m") or 0)
        elif len(kf.get("image_points", [])) >= 4:
            H_k, e_k = homography_from_points(kf["image_points"], kf["pitch_points"])
        else:
            continue
        anchors.append((read_frame(video_path, kf.get("t", 0.0)), H_k))
        calib_err = e_k if calib_err is None else max(calib_err, e_k)
    mapper = None
    if anchors:
        H_calib = anchors[0][1]
        calib_quality = "buena" if calib_err < 1.0 else ("aceptable" if calib_err < 2.5 else "mala")
        calib_quality += f" ({len(anchors)} fotogramas)"
        if v.camera_mode == "moving" or len(anchors) > 1:
            # calibración manual: manda sobre el modelo automático (que puede equivocarse en este ángulo)
            camera = None
            cam_d = (calibration or {}).get("camera")
            if cam_d and cam_d.get("plausible", True):
                from ..camera import Camera
                try:
                    camera = Camera.from_dict(cam_d)
                    if abs(camera.L - L) > 0.5 or abs(camera.W - W) > 0.5:
                        camera = None  # medidas cambiadas desde que se estimó: no fiable
                except Exception:
                    camera = None
            mapper = PitchMapper(L, W, None, anchors=anchors, use_motion=True, camera=camera)
            if camera is not None:
                calib_quality += " · cámara fija estimada"
    else:
        kp_model = make_pitch_model(v)
        if kp_model or v.camera_mode == "moving":
            mapper = PitchMapper(L, W, kp_model, use_motion=v.camera_mode == "moving" or kp_model is not None)
            if kp_model:
                calib_quality = "automática"
        if kp_model is None:
            H_calib = rough_homography(read_frame(video_path, (first + last) / 2 / fps), L, W)
            if mapper:
                mapper = PitchMapper(L, W, None, anchor=(read_frame(video_path, first / fps), H_calib))

    teams = TeamClassifier(v.color_samples_per_track)
    roles_by_track: dict[int, list[int]] = defaultdict(list)
    raw: list[dict] = []
    ball_seen = 0
    total_steps = max(1, (last - first) // step)
    done_steps = 0
    t0 = time.time()

    def process_chunk(c0: int, c1: int, id_offset: int):
        """Analiza los fotogramas [c0, c1). Devuelve lo necesario para guardarlo y reanudar."""
        nonlocal done_steps
        tracker = ByteTracker(high=max(0.45, v.conf_player), low=0.1, lost_buffer=int(eff_fps * 3))
        local_teams = TeamClassifier(v.color_samples_per_track)
        local_roles: dict[int, list[int]] = defaultdict(list)
        out, seen, last_ball = [], 0, None
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, c0)
        fi, k = c0, 0
        while fi < c1:
            ok, frame = cap.read()
            if not ok:
                break
            d = det(frame)
            if mapper:
                H, _src = mapper.update(frame, d.boxes)
                if H is None:  # aún no se ha reconocido el campo: se salta el fotograma
                    H = np.full((3, 3), np.nan)
            else:
                H = H_calib
            tids, boxes, cls_ids = tracker.update(d.boxes, d.conf, np.array([ROLE_IDS[r] for r in d.roles], dtype=int))
            tids = tids + id_offset
            feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]] if len(boxes) else np.zeros((0, 2))
            pitch_xy = project(H, feet) if np.isfinite(H).all() else np.full((len(feet), 2), np.nan)
            inside = ((pitch_xy[:, 0] > -3) & (pitch_xy[:, 0] < L + 3) &
                      (pitch_xy[:, 1] > -3) & (pitch_xy[:, 1] < W + 3)) if len(pitch_xy) else np.zeros(0, bool)
            roles = [ROLE_NAMES[int(c)] for c in cls_ids]
            if k % 3 == 0:  # muestras de color cada 3 pasos: suficiente y barato
                local_teams.add(frame, tids[inside], boxes[inside], [r for r, i in zip(roles, inside) if i])
            players = []
            for tid, (x, y), role, ins in zip(tids, pitch_xy, roles, inside):
                if ins:
                    local_roles[int(tid)].append(ROLE_IDS[role])
                    players.append([int(tid), round(float(x), 2), round(float(y), 2)])
            ball = None
            if d.ball is not None:
                centers = np.c_[(d.ball[:, 0] + d.ball[:, 2]) / 2, (d.ball[:, 1] + d.ball[:, 3]) / 2]
                bxy = project(H, centers) if np.isfinite(H).all() else np.full((len(centers), 2), np.nan)
                ok_b = (bxy[:, 0] > -2) & (bxy[:, 0] < L + 2) & (bxy[:, 1] > -2) & (bxy[:, 1] < W + 2)
                if ok_b.any():
                    cand, conf = bxy[ok_b], d.ball[ok_b, 4]
                    score = conf - 0.02 * np.linalg.norm(cand - last_ball, axis=1) if last_ball is not None else conf
                    ball = cand[int(np.argmax(score))]
                    last_ball = ball
                    seen += 1
            out.append({"f": fi, "t": round(fi / fps, 3), "p": players,
                        "b": [round(float(ball[0]), 2), round(float(ball[1]), 2)] if ball is not None else None})
            k += 1
            done_steps += 1
            if k % 25 == 0:
                frac = done_steps / total_steps
                el = time.time() - t0
                eta = el / max(1, k_new[0] + k) * max(0, total_steps - done_steps)
                progress(0.02 + 0.88 * frac, f"Analizando vídeo {frac*100:.0f}% · minuto {fi/fps/60:.0f} · quedan ~{eta/60:.0f} min")
            for _ in range(step - 1):  # saltar fotogramas que no se analizan (grab no decodifica)
                fi += 1
                if fi >= c1 or not cap.grab():
                    fi = c1
                    break
            fi += 1
        cap.release()
        return {"raw": out, "seen": seen, "roles": {str(t): r for t, r in local_roles.items()},
                "samples": {str(t): [c.tolist() for c in sm] for t, sm in local_teams.samples.items()},
                "refs": [t for t, tm in local_teams.track_team.items() if tm == OTHER]}

    # --- el vídeo se procesa en bloques de 5 min que se guardan: si Colab se corta, se reanuda ---
    chunk = max(1, int(chunk_s * fps))
    k_new = [0]  # pasos procesados en esta sesión (para estimar el tiempo restante)
    bounds = list(range(first, last, chunk))
    for ci, c0 in enumerate(bounds):
        c1 = min(last, c0 + chunk)
        ck = Path(checkpoint_dir) / f"bloque_{c0}_{c1}_{step}.json.gz" if checkpoint_dir else None
        res = None
        if ck is not None and ck.exists():
            try:
                res = json.loads(gzip.decompress(ck.read_bytes()))
                done_steps += len(res["raw"])
                progress(0.02 + 0.88 * done_steps / total_steps, f"Recuperado bloque {ci + 1}/{len(bounds)} ya analizado")
            except Exception:
                res = None
        if res is None:
            before = done_steps
            res = process_chunk(c0, c1, (ci + 1) * 1_000_000)
            k_new[0] += done_steps - before
            if ck is not None:
                tmp = ck.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(json.dumps(res, separators=(",", ":")).encode(), 5))
                tmp.replace(ck)
        raw.extend(res["raw"])
        ball_seen += res["seen"]
        for t, r in res["roles"].items():
            roles_by_track[int(t)].extend(r)
        for t, sm in res["samples"].items():
            teams.samples[int(t)] = [np.array(c, dtype=np.float32) for c in sm]
        for t in res.get("refs", []):
            teams.track_team[int(t)] = OTHER

    progress(0.91, "Separando equipos por color de camiseta")
    teams.fit()
    track_team = {}
    for tid, rl in roles_by_track.items():
        role = max(set(rl), key=rl.count)
        if role == ROLE_IDS["referee"]:
            track_team[tid] = OTHER
        elif role == ROLE_IDS["goalkeeper"]:
            track_team[tid] = -2  # portero: se asigna por posición en el motor analítico
        else:
            team = teams.team_of(tid)
            track_team[tid] = -2 if team == OTHER else team  # fuera de ambos colores: portero o árbitro

    frames = []
    for r in raw:
        frames.append({"f": r["f"], "t": r["t"], "b": r["b"],
                       "p": [[tid, track_team.get(tid, OTHER), x, y] for tid, x, y in r["p"]]})
    return {
        "meta": {**info, "analysis_fps": eff_fps, "step": step, "start_s": start_s,
                 "calibration_quality": calib_quality, "calibration_error_m": calib_err,
                 "camera_mode": v.camera_mode, "device": v.device, "weights": v.weights,
                 "ball_detection_rate": round(ball_seen / max(1, len(raw)), 3),
                 "pitch_mapping": mapper.summary() if mapper else {"fixed": 1.0},
                 "pitch": {"length": L, "width": W}},
        "team_colors": teams.team_rgb,
        "frames": frames,
    }
