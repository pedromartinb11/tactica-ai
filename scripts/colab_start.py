"""Arranque en Google Colab (lo ejecuta el cuaderno con %run). Vive en el repositorio, así que
cualquier mejora del arranque llega sola con cada actualización, sin tocar el cuaderno.

Hace: instalar dependencias (solo si han cambiado) · arrancar la app · crear el enlace público
· y quedarse vigilando: muestra el progreso de los análisis y mantiene viva la sesión de Colab.
"""
import hashlib
import os
import re
import sqlite3
import subprocess
import sys
import time

APP = "/content/tactica-ai"
BASE = os.environ.get("TACTICA_BASE", "/content/drive/MyDrive/TacticaAI")


def sh(cmd: str):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def install():
    req = open(f"{APP}/requirements.txt", "rb").read()
    tag = f"/content/.req_{hashlib.md5(req).hexdigest()[:8]}"
    if not os.path.exists(tag):
        print("📦 Instalando dependencias (~2 min la primera vez)…")
        r = sh(f"pip install -q -r {APP}/requirements.txt && apt-get -qq install -y ffmpeg")
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            sys.exit("❌ Falló la instalación")
        open(tag, "w").close()


# Modelos de fútbol ya entrenados (proyecto roboflow/sports, MIT): no hace falta cuenta ni entrenar.
PRETRAINED = {
    "futbol.pt": "17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q",   # jugadores, porteros, árbitros y balón
    "balon.pt": "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V",    # balón (específico, más preciso)
    "campo.pt": "1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf",    # 32 puntos del campo
}


def download_models():
    for name, gid in PRETRAINED.items():
        dst = f"{BASE}/modelos/{name}"
        if not os.path.exists(dst) or os.path.getsize(dst) < 1_000_000:
            print(f"⬇️  Descargando modelo {name}…")
            r = sh(f"gdown -q -O '{dst}' 'https://drive.google.com/uc?id={gid}'")
            if r.returncode != 0 or not os.path.exists(dst):
                print(f"   ⚠️ No se pudo descargar {name}: {r.stderr[-300:]}")
    if os.environ.get("TACTICA_PRECISION") == "1":
        pnl = "/content/pnl"
        if not os.path.exists(f"{pnl}/SV_lines"):
            print("⬇️  Modo precisión: descargando PnLCalib (HRNet, ~530 MB)…")
            sh(f"git clone -q --depth 1 https://github.com/mguti97/PnLCalib {pnl}/repo")
            for w in ("SV_kp", "SV_lines"):
                sh(f"wget -q -O {pnl}/{w} https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/{w}")
        if os.path.exists(f"{pnl}/SV_lines"):
            os.environ["TACTICA_PNL_DIR"] = pnl
            print("✅ Modo precisión activado (PnLCalib: 57 puntos + 23 líneas)")


def env():
    for d in ("videos", "datos", "modelos"):
        os.makedirs(f"{BASE}/{d}", exist_ok=True)
    download_models()
    os.environ["TACTICA_DATA"] = f"{BASE}/datos"
    os.environ["TACTICA_IMPORT_DIR"] = f"{BASE}/videos"
    os.environ["TACTICA_SQLITE_WAL"] = "0"
    if os.path.exists(f"{BASE}/modelos/campo.pt"):
        os.environ["TACTICA_PITCH_WEIGHTS"] = f"{BASE}/modelos/campo.pt"
        print("✅ Detección automática del campo activada")
    else:
        print("⚠️  Sin modelo del campo: el mapeo será manual")
    if os.path.exists(f"{BASE}/modelos/futbol.pt"):
        os.environ["TACTICA_WEIGHTS"] = f"{BASE}/modelos/futbol.pt"
        print("✅ Detector de jugadores/porteros/árbitros activado")
    if os.path.exists(f"{BASE}/modelos/balon.pt"):
        os.environ["TACTICA_BALL_WEIGHTS"] = f"{BASE}/modelos/balon.pt"
        print("✅ Detector de balón activado")


def start():
    sh("pkill -f 'uvicorn tactica.api' ; pkill -f cloudflared")
    time.sleep(1)
    subprocess.Popen(f"cd {APP} && uvicorn tactica.api:app --host 0.0.0.0 --port 8000 > /content/server.log 2>&1",
                     shell=True, env=os.environ.copy())
    if not os.path.exists("/content/cloudflared"):
        sh("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
           "-O /content/cloudflared && chmod +x /content/cloudflared")
    subprocess.Popen("/content/cloudflared tunnel --url http://localhost:8000 > /content/tunnel.log 2>&1", shell=True)
    for _ in range(60):
        time.sleep(1)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/content/tunnel.log").read())
        if m:
            return m.group(0)
    return None


def google_link():
    """Enlace por el proxy de Colab: solo funciona para tu cuenta de Google, pero no depende de Cloudflare."""
    try:
        from google.colab.output import eval_js
        return eval_js("google.colab.kernel.proxyPort(8000, {'cache': false})")
    except Exception:
        return None


def watch(url, glink=None):
    """Bucle de vigilancia: mientras esta celda está en marcha, Colab no da la sesión por inactiva."""
    from IPython.display import HTML, clear_output, display
    db = f"{BASE}/datos/tactica.db"
    while True:
        clear_output(wait=True)
        links = ""
        if glink:
            links += f'<h3>👉 <a href="{glink}" target="_blank">Abrir la app (enlace de Google)</a></h3>'
        if url:
            links += f'<p>Enlace alternativo (sirve también en el móvil): <a href="{url}" target="_blank">{url}</a></p>'
        display(HTML(links + '<p>Deja esta celda en marcha y la pestaña abierta mientras analizas. '
                     'Para parar la app: botón ■ de la celda.</p>'))
        try:
            con = sqlite3.connect(db, timeout=5)
            rows = con.execute("SELECT title, status, progress, message FROM matches "
                               "WHERE status IN ('queued','processing') ORDER BY updated").fetchall()
            con.close()
        except Exception:
            rows = []
        if rows:
            for title, status, prog, msg in rows:
                print(f"⏳ {title}: {status} · {100 * (prog or 0):.0f}% · {msg}")
        else:
            print("Sin análisis en marcha.", time.strftime("%H:%M"))
        if sh("pgrep -f 'uvicorn tactica.api'").returncode != 0:
            print("❌ La app se ha parado. Últimas líneas del registro:")
            print(open("/content/server.log").read()[-3000:])
            return
        time.sleep(60)


install()
env()
url = start()
for _ in range(30):  # esperar a que la app responda antes de dar el enlace
    if sh("curl -s -o /dev/null -w '%{http_code}' localhost:8000/").stdout == "200":
        break
    time.sleep(1)
glink = google_link()
if not url and not glink:
    print("❌ No se pudo crear ningún enlace. Registro:", open("/content/tunnel.log").read()[-1500:])
else:
    watch(url, glink)
