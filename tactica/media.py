"""Utilidades de vídeo con ffmpeg: compatibilidad con navegador, clips y compilaciones."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path


def probe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=codec_name,pix_fmt,width,height:format=duration", "-of", "json", path],
                         capture_output=True, text=True)
    try:
        d = json.loads(out.stdout)
        s = d["streams"][0]
        return {"codec": s.get("codec_name"), "pix_fmt": s.get("pix_fmt"), "width": s.get("width"),
                "height": s.get("height"), "duration": float(d.get("format", {}).get("duration", 0))}
    except Exception:
        return {}


def needs_web_proxy(path: str) -> bool:
    p = probe(path)
    return not (p.get("codec") == "h264" and p.get("pix_fmt") in ("yuv420p", "yuvj420p"))


def make_web_proxy(src: str, dst: str, height: int = 720):
    """Versión H.264 que cualquier navegador reproduce (vídeos HEVC de iPhone, MKV, etc.)."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vf", f"scale=-2:'min({height},ih)'",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", dst], check=True)


def cut_clip(src: str, dst: str, start: float, end: float):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0, start):.2f}", "-i", src,
                    "-t", f"{max(0.5, end - start):.2f}", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", dst], check=True)


def make_reel(src: str, dst: str, clips: list[tuple[float, float, str]]):
    """Compilación de jugadas con el título de cada una sobreimpreso."""
    with tempfile.TemporaryDirectory() as td:
        parts = []
        for n, (s, e, label) in enumerate(clips):
            part = Path(td) / f"p{n:03d}.mp4"
            safe = label.replace("'", "").replace(":", " ").replace("\\", "")[:60]
            vf = (f"scale=-2:'min(720,ih)',drawtext=text='{safe}':x=20:y=20:fontsize=28:fontcolor=white:"
                  "box=1:boxcolor=black@0.55:boxborderw=8")
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0, s):.2f}", "-i", src, "-t", f"{e - s:.2f}",
                   "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                   "-r", "25", "-c:a", "aac", "-ar", "44100", "-ac", "2", str(part)]
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode != 0:  # ffmpeg sin drawtext (sin fuentes): sin rótulo
                cmd[cmd.index("-vf") + 1] = "scale=-2:'min(720,ih)'"
                subprocess.run(cmd, check=True)
            parts.append(part)
        lst = Path(td) / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-c", "copy", "-movflags", "+faststart", dst], check=True)
