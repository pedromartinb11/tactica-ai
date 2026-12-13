"""Entrena un detector específico de fútbol (balón, portero, jugador, árbitro).

Es la mejora de precisión más importante: el modelo genérico COCO detecta mal el
balón desde lejos y no distingue árbitros ni porteros.

1. Consigue un dataset en formato YOLO con clases como ball/goalkeeper/player/referee:
   - Roboflow Universe: busca "football players detection" y exporta en formato "YOLOv8/YOLO11".
   - Mejor aún: añade 200–500 fotogramas de TUS partidos (tu cámara, tu campo, tus
     equipaciones) etiquetados en Roboflow o CVAT. Es lo que más sube la precisión.
2. En Colab (GPU T4, ~1–2 h):
       python scripts/train_detector.py --data /ruta/data.yaml --epochs 60
3. Copia runs/detect/futbol/weights/best.pt a Drive y apunta TACTICA_WEIGHTS a ese fichero.

Para el balón también puedes entrenar un modelo solo de balón a más resolución
(--imgsz 1600 --classes ball) y usarlo con TACTICA_BALL_WEIGHTS.
"""
import argparse

from ultralytics import YOLO

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data.yaml del dataset en formato YOLO")
    ap.add_argument("--model", default="yolo11m.pt", help="modelo base (yolo11s/m/l)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="futbol")
    a = ap.parse_args()
    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, name=a.name,
                mosaic=1.0, scale=0.5, fliplr=0.5, close_mosaic=10, patience=20)
    metrics = model.val()
    print("mAP50-95:", metrics.box.map, "· mAP50:", metrics.box.map50)
