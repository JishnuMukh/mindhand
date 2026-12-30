"""Ignore hands while the user's head is turned away from the camera.

This is head direction, not eye tracking: it can tell "turned to talk to
someone" from "facing the Mac", but not which part of the screen is looked at.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .config import FACE_MODEL_SHA256, FACE_MODEL_URL, FacingConfig


class FacingGate:
    """Decides from head-yaw samples whether gestures should be accepted.

    A raised hand often hides the face, so losing the face keeps the last
    answer: facing stays facing and away stays away. After ``forget_s`` without
    a face the gate opens, so a detection failure can never lock the user out.
    """

    def __init__(self, cfg: FacingConfig) -> None:
        self.cfg = cfg
        self._away = False
        self._last_seen: float | None = None

    @property
    def facing(self) -> bool:
        return not self._away

    def update(self, yaw_deg: float | None, now: float) -> bool:
        if yaw_deg is not None:
            self._last_seen = now
            # Hysteresis: turning back must be clearer than staying turned.
            limit = self.cfg.return_yaw_deg if self._away else self.cfg.away_yaw_deg
            self._away = abs(yaw_deg) > limit
        elif self._last_seen is None or now - self._last_seen > self.cfg.forget_s:
            self._away = False
        return self.facing


def yaw_from_matrix(matrix: np.ndarray) -> float:
    """Head yaw in degrees (0 = facing the camera) from MediaPipe's face pose matrix."""
    forward = np.asarray(matrix, dtype=np.float64)[:3, 2]
    return math.degrees(math.atan2(forward[0], forward[2]))


class FaceTracker:
    """Samples head yaw a few times a second with MediaPipe's FaceLandmarker."""

    def __init__(self, cfg: FacingConfig) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        model = Path(cfg.model_path)
        if not model.is_file():
            raise FileNotFoundError(
                f"Face model not found at {model}.\n"
                f"Run ./run.sh (it downloads and verifies the model), or download\n"
                f"  {FACE_MODEL_URL}\n"
                f"and check that its SHA-256 is {FACE_MODEL_SHA256}.")
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_facial_transformation_matrixes=True))
        self._interval = cfg.sample_interval_s
        self._next = float("-inf")
        self._last_ts = -1
        self.gate = FacingGate(cfg)

    def update(self, frame_bgr: np.ndarray, now: float, timestamp_ms: int) -> bool:
        if now >= self._next:
            self._next = now + self._interval
            self._last_ts = ts = max(int(timestamp_ms), self._last_ts + 1)
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                   data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            found = self._landmarker.detect_for_video(image, ts).facial_transformation_matrixes
            self.gate.update(yaw_from_matrix(found[0]) if found else None, now)
        return self.gate.facing

    def close(self) -> None:
        self._landmarker.close()
