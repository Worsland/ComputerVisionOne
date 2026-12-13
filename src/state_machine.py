"""Fusion temporelle des indicateurs par frame en états du conducteur."""

from collections import deque

try:
    from .contract import DISTRACTION, NORMAL, SOMNOLENCE, VISAGE_PERDU
except ImportError:
    from contract import DISTRACTION, NORMAL, SOMNOLENCE, VISAGE_PERDU


class StateMachine:
    """Lisse les yeux et applique les durées minimales de détection."""

    def __init__(self, cfg):
        ear = cfg.get("ear", {})
        cnn = cfg.get("cnn", {})
        mar = cfg.get("mar", {})
        pose = cfg.get("head_pose", {})
        timing = cfg.get("timing", {})

        self.ear_threshold = float(ear.get("threshold", 0.21))
        self.ear_hysteresis = float(ear.get("hysteresis", 0.02))
        self.smoothing_frames = int(ear.get("smoothing_frames", 5))
        self.cnn_threshold = float(cnn.get("threshold", 0.5))
        self.mar_threshold = float(mar.get("threshold", 0.6))
        self.yawn_min_s = float(mar.get("yawn_min_s", 1.5))
        self.yawn_count_window_s = 60.0
        self.yaw_max_deg = float(pose.get("yaw_max_deg", 30.0))
        self.pitch_min_deg = float(pose.get("pitch_min_deg", -20.0))
        self.ear_valid_yaw_deg = float(pose.get("ear_valid_yaw_deg", 35.0))
        self.drowsy_closed_s = float(timing.get("drowsy_closed_s", 2.0))
        self.distraction_s = float(timing.get("distraction_s", 2.0))
        self.face_lost_s = float(timing.get("face_lost_s", 2.0))
        self.perclos_window_s = float(timing.get("perclos_window_s", 60.0))
        self.blink_min_s = float(timing.get("blink_min_s", 0.1))
        self.blink_max_s = float(timing.get("blink_max_s", 0.4))

        positive_values = {
            "smoothing_frames": self.smoothing_frames,
            "yawn_min_s": self.yawn_min_s,
            "yaw_max_deg": self.yaw_max_deg,
            "ear_valid_yaw_deg": self.ear_valid_yaw_deg,
            "drowsy_closed_s": self.drowsy_closed_s,
            "distraction_s": self.distraction_s,
            "face_lost_s": self.face_lost_s,
            "perclos_window_s": self.perclos_window_s,
            "blink_min_s": self.blink_min_s,
            "blink_max_s": self.blink_max_s,
        }
        if any(value <= 0 for value in positive_values.values()):
            raise ValueError(
                f"les paramètres doivent être positifs : {positive_values}"
            )
        if self.blink_min_s > self.blink_max_s:
            raise ValueError(
                "timing.blink_min_s doit être inférieur ou égal à blink_max_s"
            )
        if self.ear_threshold < 0 or self.ear_hysteresis < 0 or self.mar_threshold < 0:
            raise ValueError(
                "les seuils EAR, hystérésis et MAR doivent être positifs ou nuls"
            )
        if not 0 <= self.cnn_threshold <= 1:
            raise ValueError("cnn.threshold doit être compris entre 0 et 1")

        self._closed_votes = deque(maxlen=self.smoothing_frames)
        self._eyes_closed = False
        self._closed_since = None
        self._distracted_since = None
        self._face_lost_since = None
        self._yawn_since = None
        self._yawn_events = deque()
        self._was_yawning = False
        self._blink_events = deque()
        self._last_t = None
        self._perclos_intervals = deque()
        self._previous_eyes_closed = False

    def reset(self):
        """Réinitialise les durées et fenêtres temporelles."""
        self._closed_votes.clear()
        self._eyes_closed = False
        self._closed_since = None
        self._distracted_since = None
        self._face_lost_since = None
        self._yawn_since = None
        self._yawn_events.clear()
        self._was_yawning = False
        self._blink_events.clear()
        self._last_t = None
        self._perclos_intervals.clear()
        self._previous_eyes_closed = False

    def _smooth_eye_state(self, result):
        if result.mode == "cnn":
            if result.cnn_prob is None:
                return None
            current_closed = result.cnn_prob > self.cnn_threshold
        else:
            if result.ear is None:
                return None
            if (
                result.mode == "ear"
                and result.yaw is not None
                and abs(result.yaw) > self.ear_valid_yaw_deg
            ):
                return None

            if result.ear < self.ear_threshold:
                current_closed = True
            elif result.ear > self.ear_threshold + self.ear_hysteresis:
                current_closed = False
            else:
                current_closed = self._eyes_closed

        self._closed_votes.append(current_closed)
        smoothed_closed = sum(self._closed_votes) > len(self._closed_votes) / 2
        self._eyes_closed = smoothed_closed
        return smoothed_closed

    def _update_perclos(self, t_s, eyes_closed):
        if self._last_t is not None and t_s > self._last_t:
            self._perclos_intervals.append(
                (self._last_t, t_s, self._previous_eyes_closed)
            )

        window_start = t_s - self.perclos_window_s
        while self._perclos_intervals and self._perclos_intervals[0][1] <= window_start:
            self._perclos_intervals.popleft()
        total_s = 0.0
        closed_s = 0.0
        for start, end, closed in self._perclos_intervals:
            duration = end - max(start, window_start)
            if closed is not None:
                total_s += duration
                if closed:
                    closed_s += duration
        self._previous_eyes_closed = eyes_closed
        return closed_s / total_s if total_s else 0.0

    def _update_yawn_count(self, t_s, yawning):
        if yawning and not self._was_yawning:
            self._yawn_events.append(t_s)
        self._was_yawning = yawning
        window_start = t_s - self.yawn_count_window_s
        while self._yawn_events and self._yawn_events[0] < window_start:
            self._yawn_events.popleft()
        return len(self._yawn_events)

    def _update_blink_metrics(self, t_s, completed_duration=None):
        if (
            completed_duration is not None
            and self.blink_min_s <= completed_duration <= self.blink_max_s
        ):
            self._blink_events.append((t_s, completed_duration))
        window_start = t_s - 60.0
        while self._blink_events and self._blink_events[0][0] < window_start:
            self._blink_events.popleft()
        count = len(self._blink_events)
        mean_duration = (
            sum(duration for _, duration in self._blink_events) / count
            if count
            else None
        )
        return count, mean_duration

    def update(self, result):
        """Complète un `FrameResult` avec les états lissés et leurs durées."""
        t_s = float(result.t_s)
        if self._last_t is not None and t_s < self._last_t:
            raise ValueError("les horodatages doivent être monotones")

        if not result.face_found:
            if self._face_lost_since is None:
                self._face_lost_since = t_s
            result.eyes_closed = None
            result.closed_duration_s = 0.0
            result.perclos = self._update_perclos(t_s, None)
            result.blink_count_per_min, result.blink_mean_duration_s = (
                self._update_blink_metrics(t_s)
            )
            self._closed_since = None
            self._distracted_since = None
            self._yawn_since = None
            self._was_yawning = False
            self._closed_votes.clear()
            self._eyes_closed = False
            result.yawning = False
            result.yawns_per_min = self._update_yawn_count(t_s, False)
            result.state = (
                VISAGE_PERDU
                if t_s - self._face_lost_since >= self.face_lost_s
                else NORMAL
            )
            self._last_t = t_s
            return result

        self._face_lost_since = None
        eyes_closed = self._smooth_eye_state(result)
        result.eyes_closed = eyes_closed
        completed_blink_duration = None
        if eyes_closed is True:
            if self._closed_since is None:
                self._closed_since = t_s
        elif eyes_closed is False:
            if self._closed_since is not None:
                completed_blink_duration = t_s - self._closed_since
            self._closed_since = None
        else:
            self._closed_since = None
        result.blink_count_per_min, result.blink_mean_duration_s = (
            self._update_blink_metrics(t_s, completed_blink_duration)
        )
        result.closed_duration_s = (
            max(0.0, t_s - self._closed_since)
            if self._closed_since is not None
            else 0.0
        )
        result.perclos = self._update_perclos(t_s, eyes_closed)

        if result.mar is not None and result.mar > self.mar_threshold:
            if self._yawn_since is None:
                self._yawn_since = t_s
        else:
            self._yawn_since = None
        result.yawning = (
            self._yawn_since is not None and t_s - self._yawn_since >= self.yawn_min_s
        )
        result.yawns_per_min = self._update_yawn_count(t_s, result.yawning)

        distracted = (
            result.yaw is not None and abs(result.yaw) > self.yaw_max_deg
        ) or (result.pitch is not None and result.pitch < self.pitch_min_deg)
        if distracted:
            if self._distracted_since is None:
                self._distracted_since = t_s
        else:
            self._distracted_since = None

        if result.closed_duration_s >= self.drowsy_closed_s:
            result.state = SOMNOLENCE
        elif (
            self._distracted_since is not None
            and t_s - self._distracted_since >= self.distraction_s
        ):
            result.state = DISTRACTION
        else:
            result.state = NORMAL

        self._last_t = t_s
        return result
