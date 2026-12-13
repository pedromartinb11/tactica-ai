"""Configuración central de TácticaAI.

Todos los umbrales tácticos están aquí para que un analista pueda ajustarlos
sin tocar el código del motor (p. ej. campos de fútbol 7, juveniles más pequeños…).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

DATA_DIR = Path(os.environ.get("TACTICA_DATA", Path(__file__).resolve().parent.parent / "data"))


def has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover
        return False


def has_mps() -> bool:
    try:
        import torch
        return bool(torch.backends.mps.is_available())
    except Exception:  # pragma: no cover
        return False


@dataclass
class VisionConfig:
    # Pesos del detector. Si es un modelo "de fútbol" (clases ball/goalkeeper/player/referee)
    # se usan sus clases; si es un modelo COCO se usan person + sports ball.
    weights: str = os.environ.get("TACTICA_WEIGHTS", "yolo11m.pt")
    ball_weights: str | None = os.environ.get("TACTICA_BALL_WEIGHTS") or None
    # Modelo de puntos del campo (YOLO-pose, 32 puntos): mapeo automático aunque la cámara se mueva.
    pitch_weights: str | None = os.environ.get("TACTICA_PITCH_WEIGHTS") or None
    imgsz: int = 1280
    conf_player: float = 0.30
    conf_ball: float = 0.15
    # Fotogramas que se analizan por segundo (se ajusta solo si no hay GPU).
    analysis_fps: float = 8.0
    # Detección del balón por teselas (mejor recall en cámaras lejanas, más lento).
    ball_tiles: bool = True
    device: str = "auto"
    # fixed = cámara táctica fija; moving = cámara que gira/hace zoom (grada).
    camera_mode: str = "fixed"
    # Muestras de color por track para separar equipos.
    color_samples_per_track: int = 25

    def resolve(self) -> "VisionConfig":
        if self.device == "auto":
            self.device = "cuda:0" if has_cuda() else ("mps" if has_mps() else "cpu")
        if self.pitch_weights and not os.path.exists(self.pitch_weights):
            self.pitch_weights = None
        if self.device == "cpu":
            # Sin GPU: modelo ligero, menos fps y sin teselas para que sea viable.
            if self.weights == "yolo11m.pt":
                self.weights = "yolo11n.pt"
            self.analysis_fps = min(self.analysis_fps, 5.0)
            self.imgsz = min(self.imgsz, 960)
            self.ball_tiles = False
        return self


@dataclass
class PitchConfig:
    length: float = 105.0
    width: float = 68.0


@dataclass
class TacticalConfig:
    # Posesión
    control_radius_m: float = 2.0          # distancia jugador-balón para considerar control
    possession_switch_s: float = 0.5        # tiempo mínimo para dar por buena un cambio de posesión
    loose_ball_carry_s: float = 3.0         # balón en el aire: se mantiene la posesión anterior
    # Eventos
    min_pass_distance_m: float = 3.0
    shot_min_speed_ms: float = 12.0
    shot_max_distance_m: float = 35.0
    stationary_speed_ms: float = 1.0
    set_piece_min_still_s: float = 1.5
    dribble_window_s: float = 2.0
    # Fases
    transition_window_s: float = 8.0
    set_piece_window_s: float = 10.0
    third_1: float = 35.0                   # fin del primer tercio (m desde portería propia)
    third_2: float = 70.0                   # inicio del último tercio
    low_block_max_m: float = 32.0           # altura media del bloque (desde portería propia)
    mid_block_max_m: float = 45.0
    min_segment_s: float = 2.0
    clip_pre_s: float = 3.0
    clip_post_s: float = 2.0
    # Zonas: columnas a lo largo × carriles a lo ancho (5 carriles = juego de posición)
    zone_cols: int = 6
    zone_rows: int = 5
    heat_cols: int = 21
    heat_rows: int = 14


@dataclass
class AnalysisConfig:
    vision: VisionConfig = field(default_factory=VisionConfig)
    pitch: PitchConfig = field(default_factory=PitchConfig)
    tactical: TacticalConfig = field(default_factory=TacticalConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "AnalysisConfig":
        d = d or {}
        return cls(
            vision=VisionConfig(**d.get("vision", {})),
            pitch=PitchConfig(**d.get("pitch", {})),
            tactical=TacticalConfig(**d.get("tactical", {})),
        )
