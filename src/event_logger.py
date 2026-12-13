"""Journal CSV des transitions d'état et des débuts de bâillement."""

import csv
from datetime import datetime, timezone
from pathlib import Path

EVENT_COLUMNS = (
    "timestamp_utc",
    "t_s",
    "event_type",
    "state",
    "mode",
    "ear",
    "cnn_prob",
    "mar",
    "yaw",
    "pitch",
)


class EventLogger:
    """Ajoute une ligne CSV lorsqu'un état ou un bâillement change."""

    def __init__(self, path="reports/data/events.csv"):
        self.path = Path(path)
        self._last_state = None
        self._was_yawning = False

    def record(self, result, timestamp_utc=None):
        """Enregistre la frame si elle marque un changement d'état ou un bâillement."""
        state_changed = result.state != self._last_state
        yawn_started = bool(result.yawning) and not self._was_yawning
        if not state_changed and not yawn_started:
            self._was_yawning = bool(result.yawning)
            return False

        event_types = []
        if state_changed:
            event_types.append("state_change")
        if yawn_started:
            event_types.append("yawn_start")
        timestamp = timestamp_utc or datetime.now(timezone.utc)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("timestamp_utc doit inclure un fuseau horaire")
        row = {
            "timestamp_utc": timestamp.astimezone(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "t_s": result.t_s,
            "event_type": "+".join(event_types),
            "state": result.state,
            "mode": result.mode,
            "ear": result.ear,
            "cnn_prob": result.cnn_prob,
            "mar": result.mar,
            "yaw": result.yaw,
            "pitch": result.pitch,
        }

        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=EVENT_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        self._last_state = result.state
        self._was_yawning = bool(result.yawning)
        return True
