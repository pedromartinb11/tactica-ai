"""Backend de alta precisión para reconocer el campo: PnLCalib / «No Bells, Just Whistles».

Modelos HRNet-w48 que predicen 57 puntos del campo (intersecciones de líneas, puntos de
tangencia de los círculos, palos…) y 23 líneas; de las líneas se deducen más intersecciones
(hasta ~73 puntos). Es el estado del arte abierto en calibración de cámara de fútbol
(SoccerNet, WorldCup 2014, TS-WorldCup).

Licencias: el código de PnLCalib es GPL-2.0 y NO se incluye en este repositorio; se descarga
aparte en tiempo de ejecución (scripts/colab_start.py). Los pesos son CC BY 4.0 (atribución:
Marc Gutiérrez-Pérez y Antonio Agudo, IRI CSIC-UPC).

En lugar de la calibración 3D de PnLCalib (que asume un campo de 105×68), aquí se usan sus
puntos detectados con las medidas REALES de tu campo: cada punto se ancla a la línea de
gol, al centro o a la banda que le corresponde, y las áreas mantienen su tamaño reglamentario.
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

# Coordenadas de los 57 puntos + 16 auxiliares en un campo de 105×68 (orden de PnLCalib).
_KP = [[0., 0.], [52.5, 0.], [105., 0.], [0., 13.84], [16.5, 13.84], [88.5, 13.84], [105., 13.84],
       [0., 24.84], [5.5, 24.84], [99.5, 24.84], [105., 24.84], [0., 30.34], [0., 30.34],
       [105., 30.34], [105., 30.34], [0., 37.66], [0., 37.66], [105., 37.66], [105., 37.66],
       [0., 43.16], [5.5, 43.16], [99.5, 43.16], [105., 43.16], [0., 54.16], [16.5, 54.16],
       [88.5, 54.16], [105., 54.16], [0., 68.], [52.5, 68.], [105., 68.], [16.5, 26.68],
       [52.5, 24.85], [88.5, 26.68], [16.5, 41.31], [52.5, 43.15], [88.5, 41.31], [19.99, 32.29],
       [43.68, 31.53], [61.31, 31.53], [85., 32.29], [19.99, 35.7], [43.68, 36.46], [61.31, 36.46],
       [85., 35.7], [11., 34.], [16.5, 34.], [20.15, 34.], [46.03, 27.53], [58.97, 27.53],
       [43.35, 34.], [52.5, 34.], [61.5, 34.], [46.03, 40.47], [58.97, 40.47], [84.85, 34.],
       [88.5, 34.], [94., 34.]]
_AUX = [[5.5, 0], [16.5, 0], [88.5, 0], [99.5, 0], [5.5, 13.84], [99.5, 13.84], [16.5, 24.84],
        [88.5, 24.84], [16.5, 43.16], [88.5, 43.16], [5.5, 54.16], [99.5, 54.16], [5.5, 68],
        [16.5, 68], [88.5, 68], [99.5, 68]]
_ALL = _KP + _AUX
_AERIAL = {12, 15, 16, 19}  # parte alta de los palos (no están en el suelo)


def world_point(kp_id: int, L: float, W: float) -> tuple[float, float] | None:
    """Coordenada (m) del punto `kp_id` (1-based) en un campo de L×W con áreas reglamentarias."""
    if kp_id in _AERIAL or not (1 <= kp_id <= len(_ALL)):
        return None
    x, y = _ALL[kp_id - 1]
    # eje largo: anclado a la portería izquierda, al centro o a la portería derecha
    if x <= 30:
        X = x
    elif x >= 75:
        X = L - (105.0 - x)
    else:
        X = L / 2 + (x - 52.5)
    # eje ancho: bandas, o simétrico respecto al centro (áreas, círculo, palos)
    if y == 0:
        Y = 0.0
    elif y == 68:
        Y = W
    else:
        Y = W / 2 + (y - 34.0)
    return X, Y


class PnLModel:
    """Detector de puntos y líneas del campo (HRNet). Devuelve correspondencias imagen↔campo."""

    def __init__(self, repo_dir: str, kp_weights: str, line_weights: str, device: str = "cpu",
                 kp_threshold: float = 0.3434, line_threshold: float = 0.7867):
        import torch
        import yaml
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l
        from utils.utils_heatmap import (complete_keypoints, coords_to_dict,
                                         get_keypoints_from_heatmap_batch_maxpool,
                                         get_keypoints_from_heatmap_batch_maxpool_l)
        self._fns = (complete_keypoints, coords_to_dict, get_keypoints_from_heatmap_batch_maxpool,
                     get_keypoints_from_heatmap_batch_maxpool_l)
        self.torch = torch
        self.device = device
        cfg = yaml.safe_load(open(os.path.join(repo_dir, "config", "hrnetv2_w48.yaml")))
        cfg_l = yaml.safe_load(open(os.path.join(repo_dir, "config", "hrnetv2_w48_l.yaml")))
        self.model = get_cls_net(cfg)
        self.model.load_state_dict(torch.load(kp_weights, map_location=device))
        self.model_l = get_cls_net_l(cfg_l)
        self.model_l.load_state_dict(torch.load(line_weights, map_location=device))
        self.model.to(device).eval()
        self.model_l.to(device).eval()
        if str(device).startswith("cuda"):
            self.model.half(); self.model_l.half()
        self.kp_th, self.line_th = kp_threshold, line_threshold

    def detect(self, frame_bgr: np.ndarray) -> dict[int, tuple[float, float]]:
        """{id_punto: (x_px, y_px)} en la imagen original."""
        complete_keypoints, coords_to_dict, kp_heat, line_heat = self._fns
        torch = self.torch
        h0, w0 = frame_bgr.shape[:2]
        img = cv2.cvtColor(cv2.resize(frame_bgr, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(self.device)
        if str(self.device).startswith("cuda"):
            t = t.half()
        with torch.no_grad():
            hm = self.model(t).float()
            hl = self.model_l(t).float()
        kp = coords_to_dict(kp_heat(hm[:, :-1, :, :]), threshold=self.kp_th)
        ln = coords_to_dict(line_heat(hl[:, :-1, :, :]), threshold=self.line_th)
        kp_dict, _ = complete_keypoints(kp[0], ln[0], w=960, h=540, normalize=True)
        return {int(k): (v["x"] * w0, v["y"] * h0) for k, v in kp_dict.items()}

    def correspondences(self, frame_bgr, L: float, W: float):
        from .pitch_mapper import white_lines_only
        pts = self.detect(white_lines_only(frame_bgr))
        src, dst = [], []
        for k, (x, y) in pts.items():
            wp = world_point(k, L, W)
            if wp is not None and np.isfinite([x, y]).all():
                src.append([x, y]); dst.append(wp)
        return np.array(src, float).reshape(-1, 2), np.array(dst, float).reshape(-1, 2)
