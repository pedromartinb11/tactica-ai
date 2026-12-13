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
    from getpass import getpass
    key = getpass("Pega tu Private API Key de Roboflow (roboflow.com → Settings → API Keys) y pulsa Intro: ").strip()
if not key:
    sys.exit("Sin clave de Roboflow no se puede descargar el dataset del campo.")
subprocess.run("pip install -q roboflow pyyaml", shell=True, check=True)
subprocess.run([sys.executable, "/content/tactica-ai/scripts/train_pitch_model.py", "--api-key", key, "--out", out],
               check=True)
