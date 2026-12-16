"""Calibración manual con puntos Y líneas (estilo PnL), estimando también las medidas del campo.

Con una cámara baja en la banda casi nunca se ven 4 esquinas o intersecciones bien repartidas,
pero sí trozos de líneas: la banda cercana, la línea de medio campo, el círculo central…
Aquí cada clic puede ser:
  * un PUNTO conocido (esquina del área, punto de penalti…), o
  * un punto cualquiera SOBRE UNA LÍNEA conocida (banda, medio campo, frontal del área, círculo).

Se ajusta la homografía imagen→campo minimizando a la vez el error de los puntos y la distancia
de los clics de línea a su línea. Opcionalmente también se ajustan el largo y el ancho del campo
(los campos de cantera rara vez miden 105×68): las áreas y el círculo tienen medidas
reglamentarias, así que las distancias entre ellos y las bandas delatan las medidas reales.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

from .pitch import (CIRCLE_R, GOAL_AREA_DEPTH, GOAL_AREA_WIDTH, PENALTY_DEPTH, PENALTY_SPOT, PENALTY_WIDTH,
                    landmarks, project)

# Líneas del campo que se pueden marcar con clics sueltos.
LINES = {
    "touch_top": "Banda de arriba (lejana)", "touch_bottom": "Banda de abajo (cercana)",
    "halfway": "Línea de medio campo", "goal_left": "Línea de fondo izquierda", "goal_right": "Línea de fondo derecha",
    "box_left_front": "Frontal del área izquierda", "box_right_front": "Frontal del área derecha",
    "box_left_top": "Área izq. · lateral de arriba", "box_left_bottom": "Área izq. · lateral de abajo",
    "box_right_top": "Área der. · lateral de arriba", "box_right_bottom": "Área der. · lateral de abajo",
    "six_left_front": "Frontal del área pequeña izq.", "six_right_front": "Frontal del área pequeña der.",
    "circle": "Círculo central", "arc_left": "Media luna izquierda", "arc_right": "Media luna derecha",
}


def line_residual(name: str, x: float, y: float, L: float, W: float) -> float:
    cy = W / 2
    if name == "touch_top":
        return y
    if name == "touch_bottom":
        return y - W
    if name == "halfway":
        return x - L / 2
    if name == "goal_left":
        return x
    if name == "goal_right":
        return x - L
    if name == "box_left_front":
        return x - PENALTY_DEPTH
    if name == "box_right_front":
        return x - (L - PENALTY_DEPTH)
    if name in ("box_left_top", "box_right_top"):
        return y - (cy - PENALTY_WIDTH / 2)
    if name in ("box_left_bottom", "box_right_bottom"):
        return y - (cy + PENALTY_WIDTH / 2)
    if name == "six_left_front":
        return x - GOAL_AREA_DEPTH
    if name == "six_right_front":
        return x - (L - GOAL_AREA_DEPTH)
    if name == "circle":
        return float(np.hypot(x - L / 2, y - cy) - CIRCLE_R)
    if name == "arc_left":
        return float(np.hypot(x - PENALTY_SPOT, y - cy) - CIRCLE_R)
    if name == "arc_right":
        return float(np.hypot(x - (L - PENALTY_SPOT), y - cy) - CIRCLE_R)
    raise KeyError(name)


def fit(items: list[dict], L0: float, W0: float, estimate_dims: bool = True) -> dict:
    """items: [{"img": [x, y], "landmark": "left_penalty_spot"} | {"img": [...], "line": "halfway"}].

    Devuelve H (imagen→campo), error de puntos y líneas (m) y medidas estimadas.
    """
    pts = [i for i in items if i.get("landmark")]
    lns = [i for i in items if i.get("line")]
    if len(pts) < 4 and len(pts) + len(lns) < 6:
        raise ValueError("Marca al menos 4 puntos, o 3 puntos y varios clics sobre líneas")
    lm0 = landmarks(L0, W0)
    # inicialización: homografía solo con puntos (y, si faltan, con clics de línea proyectados a su línea)
    src = [p["img"] for p in pts]
    dst = [lm0[p["landmark"]] for p in pts]
    if len(src) < 4:
        raise ValueError("Para empezar hacen falta al menos 4 puntos conocidos (esquinas, área, centro…)")
    H0, _ = cv2.findHomography(np.float64(src), np.float64(dst), 0)
    if H0 is None:
        raise ValueError("Puntos degenerados (¿en línea recta?)")
    H0 = H0 / H0[2, 2]
    img_p = np.float64(src)
    img_l = np.float64([l["img"] for l in lns]).reshape(-1, 2)
    names_p = [p["landmark"] for p in pts]
    names_l = [l["line"] for l in lns]
    n_dims = 2 if estimate_dims else 0

    def unpack(v):
        H = np.append(v[:8], 1.0).reshape(3, 3)
        L, W = (v[8], v[9]) if estimate_dims else (L0, W0)
        return H, L, W

    def residuals(v):
        H, L, W = unpack(v)
        lm = landmarks(L, W)
        r = []
        if len(img_p):
            pp = project(H, img_p)
            for (x, y), n in zip(pp, names_p):
                tx, ty = lm[n]
                r += [x - tx, y - ty]
        if len(img_l):
            pl = project(H, img_l)
            for (x, y), n in zip(pl, names_l):
                r.append(line_residual(n, x, y, L, W))
        if estimate_dims:  # prior suave: sin pruebas, se quedan las medidas indicadas
            r += [(L - L0) / 15.0, (W - W0) / 15.0]
        return np.array(r)

    v0 = np.r_[H0.ravel()[:8], [L0, W0][:n_dims]]
    lb = np.r_[np.full(8, -np.inf), [60.0, 35.0][:n_dims]]
    ub = np.r_[np.full(8, np.inf), [125.0, 95.0][:n_dims]]
    sol = least_squares(residuals, v0, bounds=(lb, ub), loss="soft_l1", f_scale=1.0, max_nfev=4000)
    H, L, W = unpack(sol.x)
    lm = landmarks(L, W)
    pe = (np.linalg.norm(project(H, img_p) - np.float64([lm[n] for n in names_p]), axis=1)
          if len(img_p) else np.zeros(0))
    le = (np.abs([line_residual(n, x, y, L, W) for (x, y), n in zip(project(H, img_l), names_l)])
          if len(img_l) else np.zeros(0))
    err = float(np.sqrt(np.mean(np.r_[pe ** 2, le ** 2]))) if len(pe) + len(le) else 0.0
    # reparto de los puntos sobre el campo (para avisar si están todos juntos)
    allp = np.r_[project(H, img_p), project(H, img_l)] if len(img_l) else project(H, img_p)
    spread = float(cv2.contourArea(cv2.convexHull(np.float32(allp)))) / (L * W) if len(allp) >= 3 else 0.0
    return {"H": H, "L": round(float(L), 1), "W": round(float(W), 1), "error_m": round(err, 2),
            "point_errors": pe.round(2).tolist(), "line_errors": np.asarray(le).round(2).tolist(),
            "spread": round(spread, 3)}


def evaluate(H: np.ndarray, items: list[dict], L: float, W: float) -> dict:
    """Error (m) de una homografía dada (p. ej. ajustada a mano) respecto a los puntos y clics marcados."""
    lm = landmarks(L, W)
    pts = [i for i in items if i.get("landmark") in lm]
    lns = [i for i in items if i.get("line") in LINES]
    pe = (np.linalg.norm(project(H, np.float64([p["img"] for p in pts])) - np.float64([lm[p["landmark"]] for p in pts]), axis=1)
          if pts else np.zeros(0))
    le = (np.abs([line_residual(l["line"], x, y, L, W)
                  for (x, y), l in zip(project(H, np.float64([l["img"] for l in lns])), lns)]) if lns else np.zeros(0))
    err = float(np.sqrt(np.mean(np.r_[pe ** 2, le ** 2]))) if len(pe) + len(le) else 0.0
    allp = [p["img"] for p in pts] + [l["img"] for l in lns]
    spread = 0.0
    if len(allp) >= 3:
        pp = project(H, np.float64(allp))
        spread = float(cv2.contourArea(cv2.convexHull(np.float32(pp)))) / (L * W)
    return {"error_m": round(err, 2), "spread": round(spread, 3)}
