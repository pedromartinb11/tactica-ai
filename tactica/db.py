"""Persistencia: SQLite para clubes, usuarios y partidos; ficheros por partido para los datos pesados.

SQLite aguanta sin problema decenas de clubes. Para escalar a muchos clientes basta
con cambiar `connect()` por PostgreSQL: las consultas son SQL estándar.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from .config import DATA_DIR

_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS clubs (id INTEGER PRIMARY KEY, name TEXT NOT NULL, plan TEXT DEFAULT 'free',
    created REAL);
CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, club_id INTEGER NOT NULL REFERENCES clubs(id),
    email TEXT UNIQUE NOT NULL, name TEXT, pw_hash TEXT NOT NULL, salt TEXT NOT NULL, role TEXT DEFAULT 'admin',
    created REAL);
CREATE TABLE IF NOT EXISTS tokens (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created REAL);
CREATE TABLE IF NOT EXISTS matches (id INTEGER PRIMARY KEY, club_id INTEGER NOT NULL, title TEXT,
    match_date TEXT, status TEXT, progress REAL DEFAULT 0, message TEXT, video_name TEXT,
    config TEXT, calibration TEXT, team_names TEXT, my_team INTEGER, duration REAL,
    created REAL, updated REAL);
CREATE INDEX IF NOT EXISTS ix_matches_club ON matches(club_id);
CREATE INDEX IF NOT EXISTS ix_matches_status ON matches(status);
"""


def db_path() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR / "tactica.db"


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(db_path(), timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    # En Google Drive (Colab) WAL no es fiable: TACTICA_SQLITE_WAL=0
    if os.environ.get("TACTICA_SQLITE_WAL", "1") == "1":
        con.execute("PRAGMA journal_mode=WAL")
    return con


def init():
    with connect() as con:
        con.executescript(SCHEMA)


def match_dir(mid: int) -> Path:
    d = DATA_DIR / "matches" / str(mid)
    d.mkdir(parents=True, exist_ok=True)
    return d


# --- usuarios ---
def _hash(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 200_000).hex()


def create_user(club: str, email: str, password: str, name: str = "") -> int:
    salt = secrets.token_hex(16)
    with connect() as con:
        cid = con.execute("INSERT INTO clubs(name, created) VALUES(?,?)", (club, time.time())).lastrowid
        return con.execute("INSERT INTO users(club_id,email,name,pw_hash,salt,created) VALUES(?,?,?,?,?,?)",
                           (cid, email.lower().strip(), name, _hash(password, salt), salt, time.time())).lastrowid


def login(email: str, password: str) -> str | None:
    with connect() as con:
        u = con.execute("SELECT * FROM users WHERE email=?", (email.lower().strip(),)).fetchone()
        if not u or not secrets.compare_digest(u["pw_hash"], _hash(password, u["salt"])):
            return None
        tok = secrets.token_urlsafe(32)
        con.execute("INSERT INTO tokens VALUES(?,?,?)", (tok, u["id"], time.time()))
        return tok


def user_by_token(tok: str):
    with connect() as con:
        return con.execute("""SELECT u.id, u.email, u.name, u.club_id, c.name AS club FROM tokens t
                              JOIN users u ON u.id=t.user_id JOIN clubs c ON c.id=u.club_id
                              WHERE t.token=?""", (tok,)).fetchone()


# --- partidos ---
def create_match(club_id: int, title: str, match_date: str, video_name: str, config: dict) -> int:
    now = time.time()
    with connect() as con:
        return con.execute("""INSERT INTO matches(club_id,title,match_date,status,message,video_name,config,
                              team_names,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                           (club_id, title, match_date, "uploaded", "Vídeo subido. Calibra el campo y lanza el análisis.",
                            video_name, json.dumps(config), json.dumps(["Equipo A", "Equipo B"]), now, now)).lastrowid


def get_match(mid: int, club_id: int | None = None):
    with connect() as con:
        q = "SELECT * FROM matches WHERE id=?" + (" AND club_id=?" if club_id is not None else "")
        r = con.execute(q, (mid,) if club_id is None else (mid, club_id)).fetchone()
        return dict(r) if r else None


def list_matches(club_id: int):
    with connect() as con:
        return [dict(r) for r in con.execute(
            "SELECT id,title,match_date,status,progress,message,duration,created FROM matches "
            "WHERE club_id=? ORDER BY created DESC", (club_id,))]


def update_match(mid: int, **kw):
    if not kw:
        return
    kw["updated"] = time.time()
    for k in ("config", "calibration", "team_names"):
        if k in kw and not isinstance(kw[k], str):
            kw[k] = json.dumps(kw[k])
    cols = ",".join(f"{k}=?" for k in kw)
    with _lock, connect() as con:
        con.execute(f"UPDATE matches SET {cols} WHERE id=?", (*kw.values(), mid))


def claim_next_job():
    """Toma atómicamente el siguiente partido en cola (seguro con varios workers)."""
    with _lock, connect() as con:
        con.execute("BEGIN IMMEDIATE")
        r = con.execute("SELECT id FROM matches WHERE status='queued' ORDER BY updated LIMIT 1").fetchone()
        if not r:
            con.execute("COMMIT")
            return None
        con.execute("UPDATE matches SET status='processing', progress=0, updated=? WHERE id=?", (time.time(), r["id"]))
        con.execute("COMMIT")
        return r["id"]


def delete_match(mid: int):
    import shutil
    with connect() as con:
        con.execute("DELETE FROM matches WHERE id=?", (mid,))
    shutil.rmtree(DATA_DIR / "matches" / str(mid), ignore_errors=True)


# --- ficheros JSON comprimidos ---
def save_json(path: Path, obj, compress: bool = True):
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(obj, separators=(",", ":")).encode()
    tmp.write_bytes(gzip.compress(data, 5) if compress else data)
    tmp.replace(path)


def load_json(path: Path):
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)
