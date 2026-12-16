"""Modelo físico de cámara para grabaciones desde la grada (pan / tilt / zoom).

Una cámara sobre trípode en la grada no se desplaza: solo gira y hace zoom. Eso
significa que TODAS las homografías imagen→campo del partido comparten el mismo
centro óptico C = (x, y, altura). Con los fotogramas calibrados se estima C una
vez; después cada fotograma solo tiene 4 incógnitas (giro en 3 ejes + focal)
en lugar de 8, y cualquier homografía (de la propuesta automática o del
seguimiento de movimiento) se «encaja» en una cámara físicamente posible.
Así la perspectiva no se deforma aunque la cadena de movimiento derive.

Convenio: H mapea imagen→campo (metros); G = H⁻¹ mapea campo→imagen.
Punto principal en el centro de la imagen, píxeles cuadrados.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares


def _T(w, h):
    return np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])


def decompose(H_img2pitch: np.ndarray, w: int, h: int, L: float = 105, W: float = 68):
    """Devuelve (f, R, C) a partir de una homografía, o None si no es una cámara plausible."""
    try:
        G = _T(w, h) @ np.linalg.inv(np.asarray(H_img2pitch, float))
    except np.linalg.LinAlgError:
        return None
    g1, g2 = G[:, 0], G[:, 1]
    cands = []
    den = g1[2] * g2[2]
    if abs(den) > 1e-12:
        f2 = -(g1[0] * g2[0] + g1[1] * g2[1]) / den
        if f2 > 0:
            cands.append(f2)
    den = g1[2] ** 2 - g2[2] ** 2
    if abs(den) > 1e-12:
        f2 = (g2[0] ** 2 + g2[1] ** 2 - g1[0] ** 2 - g1[1] ** 2) / den
        if f2 > 0:
            cands.append(f2)
    f = float(np.sqrt(np.median(cands))) if cands else float(w)
    f = float(np.clip(f, 0.25 * w, 12 * w))
    Kinv = np.diag([1 / f, 1 / f, 1.0])
    m = Kinv @ G
    lam = 2.0 / (np.linalg.norm(m[:, 0]) + np.linalg.norm(m[:, 1]))
    # el centro del campo tiene que quedar delante de la cámara
    if lam * (m[2] @ [L / 2, W / 2, 1.0]) < 0:
        lam = -lam
    r1, r2, t = lam * m[:, 0], lam * m[:, 1], lam * m[:, 2]
    R = np.c_[r1, r2, np.cross(r1, r2)]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    C = -R.T @ t
    return f, R, C


def compose(rvec, f, C, w, h) -> np.ndarray:
    """Homografía imagen→campo de una cámara con rotación `rvec`, focal `f` y centro `C`."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))
    t = -R @ np.asarray(C, float)
    G = np.linalg.inv(_T(w, h)) @ np.diag([f, f, 1.0]) @ np.c_[R[:, 0], R[:, 1], t]
    H = np.linalg.inv(G)
    return H / H[2, 2]


def _proj_cam(rvec, f, C, P, w, h):
    R, _ = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))
    pc = (np.c_[P, np.zeros(len(P))] - C) @ R.T
    z = np.where(np.abs(pc[:, 2]) < 1e-6, 1e-6, pc[:, 2])
    return np.c_[f * pc[:, 0] / z + w / 2, f * pc[:, 1] / z + h / 2], pc[:, 2]


def visible_grid(H_img2pitch, w, h, L, W, step=4.0, margin=0.02):
    """Puntos del campo (rejilla) que se ven en la imagen según H, con su posición en píxeles."""
    xs = np.arange(-4, L + 4.01, step)
    ys = np.arange(-4, W + 4.01, step)
    P = np.array([[x, y] for x in xs for y in ys], float)
    G = np.linalg.inv(H_img2pitch)
    hom = np.c_[P, np.ones(len(P))] @ G.T
    ok = np.abs(hom[:, 2]) > 1e-9
    uv = np.full((len(P), 2), np.nan)
    uv[ok] = hom[ok, :2] / hom[ok, 2:3]
    # delante de la cámara: mismo signo que el centro del campo
    sc = np.sign(np.r_[L / 2, W / 2, 1.0] @ G[2]) or 1.0
    front = hom[:, 2] * sc > 0
    mx, my = margin * w, margin * h
    inside = front & np.isfinite(uv).all(1) & (uv[:, 0] > -mx) & (uv[:, 0] < w + mx) & (uv[:, 1] > -my) & (uv[:, 1] < h + my)
    return P[inside], uv[inside]


class Camera:
    """Cámara fija en la grada: centro óptico común a todo el partido."""

    def __init__(self, C, w, h, L, W):
        self.C = np.asarray(C, float)
        self.w, self.h, self.L, self.W = int(w), int(h), float(L), float(W)

    # ---------- ajuste a partir de fotogramas calibrados ----------
    @classmethod
    def fit(cls, Hs: list, w: int, h: int, L: float, W: float):
        """Estima la cámara común a varias homografías. Devuelve (Camera, info) o (None, motivo)."""
        data, init = [], []
        for H in Hs:
            H = np.asarray(H, float)
            P, uv = visible_grid(H, w, h, L, W)
            d = decompose(H, w, h, L, W)
            if d is None or len(P) < 6:
                continue
            f, R, C = d
            rvec, _ = cv2.Rodrigues(R)
            data.append((P, uv))
            init.append((rvec.ravel(), f, C))
        if not data:
            return None, "Ningún fotograma calibrado sirve para estimar la cámara"
        C0 = np.median([c for _, _, c in init], axis=0)
        v0 = np.r_[C0, np.concatenate([np.r_[r, np.log(f)] for r, f, _ in init])]
        scale = max(w, h) / 1000.0

        def res(v):
            C = v[:3]
            out = []
            for i, (P, uv) in enumerate(data):
                r, lf = v[3 + 4 * i:6 + 4 * i], v[6 + 4 * i]
                p, z = _proj_cam(r, np.exp(lf), C, P, w, h)
                e = (p - uv) / scale
                e[z <= 0] = 50.0
                out.append(e.ravel())
            return np.concatenate(out)

        sol = least_squares(res, v0, loss="soft_l1", f_scale=3.0, max_nfev=3000)
        cam = cls(sol.x[:3], w, h, L, W)
        per = []
        r = res(sol.x)
        k = 0
        for P, _ in data:
            n = 2 * len(P)
            per.append(round(float(np.sqrt(np.mean(r[k:k + n] ** 2)) * scale), 1))
            k += n
        info = cam.describe()
        info["px_error_per_kf"] = per
        info["consistent"] = bool(max(per) < 0.012 * w)
        return cam, info

    def describe(self) -> dict:
        x, y, z = self.C
        # distancia a la banda más cercana
        side = "banda de abajo (cercana)" if y > self.W / 2 else "banda de arriba"
        dist = (y - self.W) if y > self.W / 2 else -y
        return {"C": [round(float(v), 2) for v in self.C], "w": self.w, "h": self.h,
                "height_m": round(abs(float(z)), 1), "dist_touchline_m": round(float(dist), 1),
                "along_m": round(float(x), 1), "side": side,
                "plausible": bool(1.0 < abs(z) < 60 and -5 < dist < 120 and -40 < x < self.L + 40)}

    def to_dict(self):
        return {"C": self.C.tolist(), "w": self.w, "h": self.h, "L": self.L, "W": self.W}

    @classmethod
    def from_dict(cls, d):
        return cls(d["C"], d["w"], d["h"], d["L"], d["W"])

    # ---------- encajar una homografía cualquiera en esta cámara ----------
    def snap(self, H: np.ndarray, sx: float = 1.0) -> np.ndarray:
        """Devuelve la homografía más parecida a H que esta cámara puede producir (solo gira y hace zoom).

        `sx`: factor si las imágenes de H están a otra escala que las del ajuste (p. ej. fotogramas reducidos).
        """
        w, h = self.w * sx, self.h * sx
        H = np.asarray(H, float)
        P, uv = visible_grid(H, w, h, self.L, self.W, step=6.0)
        if len(P) < 6:
            return H
        d = decompose(H, w, h, self.L, self.W)
        if d is None:
            return H
        f0, R0, _ = d
        r0, _ = cv2.Rodrigues(R0)
        C = self.C

        def res(v):
            p, z = _proj_cam(v[:3], np.exp(v[3]), C, P, w, h)
            e = (p - uv) / (max(w, h) / 1000.0)
            e[z <= 0] = 50.0
            return e.ravel()

        sol = least_squares(res, np.r_[r0.ravel(), np.log(f0)], loss="soft_l1", f_scale=3.0, max_nfev=200)
        Hs = compose(sol.x[:3], np.exp(sol.x[3]), C, w, h)
        if not np.isfinite(Hs).all():
            return H
        return Hs
