"""Saca fotogramas repartidos de un partido para etiquetarlos (p. ej. en Roboflow) y afinar los modelos.

    python scripts/export_frames.py "/content/drive/MyDrive/TacticaAI/videos/partido.mp4" --n 150 --out /content/drive/MyDrive/TacticaAI/fotogramas
"""
import argparse
import os

import cv2

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    base = os.path.splitext(os.path.basename(a.video))[0].replace(" ", "_")
    for k in range(a.n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / a.n))
        ok, f = cap.read()
        if ok:
            cv2.imwrite(os.path.join(a.out, f"{base}_{k:04d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Fotogramas guardados en", a.out)
