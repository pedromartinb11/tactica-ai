"""Entrena el modelo del campo en Colab leyendo la clave de Roboflow de los «Secretos» de Colab."""
import os
import subprocess
import sys

BASE = os.environ.get("TACTICA_BASE", "/content/drive/MyDrive/TacticaAI")
out = f"{BASE}/modelos/campo.pt"
if os.path.exists(out):
    sys.exit("✅ Ya tienes el modelo del campo. No hace falta entrenarlo otra vez.")
try:
    from google.colab import userdata
    key = userdata.get("ROBOFLOW_API_KEY")
except Exception:
    key = os.environ.get("ROBOFLOW_API_KEY")
if not key:
    sys.exit("Falta la clave: icono de la llave 🔑 (izquierda) → Añadir secreto → nombre ROBOFLOW_API_KEY")
subprocess.run("pip install -q roboflow pyyaml", shell=True, check=True)
subprocess.run([sys.executable, "/content/tactica-ai/scripts/train_pitch_model.py", "--api-key", key, "--out", out],
               check=True)
