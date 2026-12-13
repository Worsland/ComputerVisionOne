"""Détection des 478 landmarks faciaux avec MediaPipe Face Landmarker."""

from pathlib import Path

import cv2
import numpy as np

try:
    from .contract import N_LANDMARKS
except ImportError:
    from contract import N_LANDMARKS


class LandmarkDetector:
    """Détecteur MediaPipe en mode vidéo, avec horodatages strictement croissants."""

    def __init__(self, model_path="models/face_landmarker.task"):
        model = Path(model_path)
        if not model.is_file():
            raise FileNotFoundError(f"modèle MediaPipe introuvable : {model}")

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self._detector = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = None

    def detect(self, frame_bgr, t_ms: int):
        """Renvoie les landmarks en pixels, ou `None` si aucun visage n'est détecté."""
        if not isinstance(frame_bgr, np.ndarray):
            raise TypeError("frame_bgr doit être un tableau NumPy")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.size == 0:
            raise ValueError("frame_bgr doit être une image BGR non vide")
        if frame_bgr.dtype != np.uint8:
            raise TypeError("frame_bgr doit être de type uint8")
        if (
            isinstance(t_ms, bool)
            or not isinstance(t_ms, (int, np.integer))
            or t_ms < 0
        ):
            raise ValueError("t_ms doit être un entier positif ou nul")
        if self._last_timestamp_ms is not None and t_ms <= self._last_timestamp_ms:
            raise ValueError(
                "les horodatages MediaPipe doivent être strictement croissants"
            )

        from mediapipe import Image, ImageFormat

        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image(image_format=ImageFormat.SRGB, data=frame_rgb)
        result = self._detector.detect_for_video(image, int(t_ms))
        self._last_timestamp_ms = int(t_ms)
        if not result.face_landmarks:
            return None

        face = result.face_landmarks[0]
        if len(face) != N_LANDMARKS:
            raise ValueError(
                f"MediaPipe a renvoyé {len(face)} landmarks, {N_LANDMARKS} attendus"
            )
        landmarks = np.array(
            [(point.x * width, point.y * height) for point in face], dtype=np.float32
        )
        if not np.isfinite(landmarks).all():
            raise ValueError("MediaPipe a renvoyé des coordonnées non finies")
        return landmarks

    def close(self):
        """Libère les ressources MediaPipe."""
        self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
