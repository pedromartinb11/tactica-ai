"""Entrena el modelo que reconoce las líneas del campo (32 puntos clave) para el mapeo automático.

Usa el dataset público de Roboflow «football-field-detection» (el del proyecto `roboflow/sports`).
Necesitas una API key gratuita de Roboflow: roboflow.com → crea cuenta → Settings → API Keys.

    python scripts/train_pitch_model.py --api-key TU_KEY --out /content/drive/MyDrive/TacticaAI/modelos/campo.pt

Antes de entrenar comprueba que el orden de los 32 puntos del dataset coincide con el que usa
la app (`layout32`): si no coincide, avisa y para, porque el mapeo saldría mal.

Para mejorar con tus partidos: sube a ese mismo proyecto (haz un fork en Roboflow) 100–200
fotogramas de tus vídeos de Veo etiquetados con los mismos 32 puntos y vuelve a entrenar.
"""
import argparse
import glob
import os
import shutil
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tactica.vision.pitch_mapper import layout32  # noqa: E402


def check_layout(ds_dir: str) -> float:
    """Error mediano (m) al ajustar las etiquetas del dataset al plano de 32 puntos de la app."""
    lay = layout32(105.0, 68.0)  # medidas habituales de los estadios del dataset
    errs = []
    for lbl in glob.glob(os.path.join(ds_dir, "train", "labels", "*.txt"))[:300]:
        img = lbl.replace(os.sep + "labels" + os.sep, os.sep + "images" + os.sep).rsplit(".", 1)[0]
        cand = [p for p in glob.glob(img + ".*")]
        if not cand:
            continue
        h, w = cv2.imread(cand[0]).shape[:2]
        for row in open(lbl).read().split("\n"):
            v = row.split()
            if len(v) < 5 + 32 * 3:
                continue
            k = np.array(v[5:5 + 96], float).reshape(32, 3)
            vis = k[:, 2] > 0
            if vis.sum() < 6:
                continue
            src = k[vis, :2] * [w, h]
            H, inl = cv2.findHomography(src, lay[vis], 0)
            if H is None:
                continue
            proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
            errs.append(float(np.median(np.linalg.norm(proj - lay[vis], axis=1))))
    return float(np.median(errs)) if errs else float("nan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--workspace", default="roboflow-jvuqo")
    ap.add_argument("--project", default="football-field-detection-f07vi")
    ap.add_argument("--version", type=int, default=14)
    ap.add_argument("--model", default="yolo11m-pose.pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True, help="dónde guardar el modelo entrenado (.pt)")
    a = ap.parse_args()

    from roboflow import Roboflow
    rf = Roboflow(api_key=a.api_key)
    project = rf.workspace(a.workspace).project(a.project)
    try:
        ds = project.version(a.version).download("yolov8", location="/content/pitch_ds" if os.path.isdir("/content") else "pitch_ds")
    except Exception as e:  # versión no disponible: la última
        print("Versión", a.version, "no disponible:", e)
        ds = project.version(max(int(str(v.version).split("/")[-1]) for v in project.versions())).download("yolov8")
    data_yaml = os.path.join(ds.location, "data.yaml")

    err = check_layout(ds.location)
    print(f"Comprobación del orden de los 32 puntos: error mediano {err:.2f} m")
    if not (err < 2.5):
        sys.exit("El orden de puntos del dataset no coincide con el de la app. No entreno para no "
                 "generar un modelo que mapearía mal el campo. Pásame este mensaje.")

    # el volteo horizontal intercambia izquierda/derecha: hay que desactivarlo (no hay flip_idx fiable)
    cfg = yaml.safe_load(open(data_yaml))
    cfg.pop("flip_idx", None)
    yaml.safe_dump(cfg, open(data_yaml, "w"))

    from ultralytics import YOLO
    model = YOLO(a.model)
    model.train(data=data_yaml, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, name="campo", fliplr=0.0,
                mosaic=0.0, degrees=0, scale=0.3, translate=0.1, patience=40, plots=False)
    best = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    shutil.copy(best, a.out)
    print("✅ Modelo del campo guardado en", a.out)
