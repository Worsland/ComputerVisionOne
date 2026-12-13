"""Pipeline par frame : prétraitement, landmarks, indicateurs et fusion."""

import math
import time

import numpy as np

try:
    from .contract import LEFT_EYE, MOUTH, RIGHT_EYE, FrameResult
    from .features import eye_aspect_ratio, head_pose, mouth_aspect_ratio
    from .landmarks import LandmarkDetector
    from .preprocessing import preprocess
    from .state_machine import StateMachine
except ImportError:
    from contract import LEFT_EYE, MOUTH, RIGHT_EYE, FrameResult
    from features import eye_aspect_ratio, head_pose, mouth_aspect_ratio
    from landmarks import LandmarkDetector
    from preprocessing import preprocess
    from state_machine import StateMachine


class Pipeline:
    """Transforme une frame BGR en `FrameResult` compatible avec le contrat."""

    def __init__(self, cfg, mode="ear", *, detector=None, eye_cnn=None):
        if mode not in {"ear", "cnn", "both"}:
            raise ValueError("mode doit être 'ear', 'cnn' ou 'both'")
        self.cfg = cfg
        self.mode = mode
        self._preprocessing = cfg.get("preprocessing", {})
        self._cnn_config = cfg.get("cnn", {})
        self._model_path = self._cnn_config.get("model_path", "models/eye_cnn.keras")
        self._detector = detector or LandmarkDetector(
            cfg.get("landmarks", {}).get("model_path", "models/face_landmarker.task")
        )
        self._eye_cnn = eye_cnn
        self._state_machine = StateMachine(cfg)
        self._last_t_s = None
        if mode in {"cnn", "both"} and self._eye_cnn is None:
            self._load_eye_cnn()

    def _load_eye_cnn(self):
        try:
            from .eye_classifier import EyeCNN
        except ImportError:
            from eye_classifier import EyeCNN
        self._eye_cnn = EyeCNN(self._model_path)

    def set_mode(self, mode):
        """Change le détecteur de décision et réinitialise son historique temporel."""
        if mode not in {"ear", "cnn", "both"}:
            raise ValueError("mode doit être 'ear', 'cnn' ou 'both'")
        if mode in {"cnn", "both"} and self._eye_cnn is None:
            self._load_eye_cnn()
        self.mode = mode
        self._state_machine.reset()

    def process(self, frame_bgr, t_s, *, instant=False):
        """Traite une frame à l'instant `t_s` (secondes depuis le début).

        Si `instant=True`, bypass la machine à états et décide sur les seuils bruts
        (utile pour images uniques sans continuité temporelle).
        """
        if not isinstance(t_s, (int, float)) or not math.isfinite(t_s) or t_s < 0:
            raise ValueError("t_s doit être un nombre fini positif ou nul")
        t_s = float(t_s)
        if self._last_t_s is not None and t_s <= self._last_t_s:
            raise ValueError(
                "les horodatages du pipeline doivent être strictement croissants"
            )

        started = time.perf_counter()
        width = self._preprocessing.get("width", 640)
        denoise = self._preprocessing.get("denoise", "gaussian")
        clahe = self._preprocessing.get("clahe", True)
        clip = self._preprocessing.get("clahe_clip", 2.0)
        grid = self._preprocessing.get("clahe_grid", 8)
        reference = preprocess(
            frame_bgr,
            use_clahe=False,
            width=width,
            denoise=denoise,
            clahe_clip=clip,
            clahe_grid=grid,
        )
        detector_frame = (
            reference
            if not clahe
            else preprocess(
                frame_bgr,
                use_clahe=True,
                width=width,
                denoise=denoise,
                clahe_clip=clip,
                clahe_grid=grid,
            )
        )
        landmarks = self._detector.detect(detector_frame, round(t_s * 1000))
        result = FrameResult(
            t_s=t_s,
            face_found=landmarks is not None,
            landmarks=landmarks,
            mode=self.mode,
        )

        if landmarks is not None:
            result.ear = float(
                (
                    eye_aspect_ratio(landmarks[RIGHT_EYE])
                    + eye_aspect_ratio(landmarks[LEFT_EYE])
                )
                / 2.0
            )
            result.mar = mouth_aspect_ratio(
                landmarks[MOUTH["top"]],
                landmarks[MOUTH["bottom"]],
                landmarks[MOUTH["left"]],
                landmarks[MOUTH["right"]],
            )
            pose = head_pose(landmarks, reference.shape)
            if pose is not None:
                result.yaw, result.pitch, result.roll = pose

            if self.mode in {"cnn", "both"}:
                try:
                    from .eye_classifier import crop_eyes
                except ImportError:
                    from eye_classifier import crop_eyes
                crop_frame = reference
                if self._cnn_config.get("use_clahe", False):
                    crop_frame = preprocess(
                        frame_bgr,
                        use_clahe=True,
                        width=width,
                        denoise=denoise,
                        clahe_clip=clip,
                        clahe_grid=grid,
                    )
                crops = crop_eyes(
                    crop_frame,
                    landmarks,
                    scale=self._cnn_config.get("crop_scale", 1.8),
                )
                if crops:
                    result.cnn_prob = float(
                        np.mean(self._eye_cnn.closed_prob_many(crops))
                    )

        if instant:
            # Décision instantanée sans machine à états
            ear_th = self.cfg.get("ear", {}).get("threshold", 0.21)
            mar_th = self.cfg.get("mar", {}).get("threshold", 0.6)
            yaw_max = self.cfg.get("head_pose", {}).get("yaw_max_deg", 30.0)
            pitch_min = self.cfg.get("head_pose", {}).get("pitch_min_deg", -20.0)
            cnn_th = self.cfg.get("cnn", {}).get("threshold", 0.5)

            eyes_closed = False
            if self.mode == "cnn" and result.cnn_prob is not None:
                eyes_closed = result.cnn_prob > cnn_th
            elif self.mode in {"ear", "both"} and result.ear is not None:
                eyes_closed = result.ear < ear_th

            yawning = result.mar is not None and result.mar > mar_th
            distracted = (
                (result.yaw is not None and abs(result.yaw) > yaw_max)
                or (result.pitch is not None and result.pitch < pitch_min)
            )

            if eyes_closed:
                result.state = "SOMNOLENCE_SUSPECTEE"
            elif distracted:
                result.state = "DISTRACTION_SUSPECTEE"
            elif yawning:
                result.state = "NORMAL"  # bâillement = indice, pas alerte directe
            else:
                result.state = "NORMAL"

            result.eyes_closed = eyes_closed
            result.yawning = yawning
        else:
            result = self._state_machine.update(result)

        elapsed = time.perf_counter() - started
        result.fps = 1.0 / elapsed if elapsed > 0 else 0.0
        self._last_t_s = t_s
        return result

    def close(self):
        """Libère les ressources détenues par les modèles."""
        self._detector.close()
