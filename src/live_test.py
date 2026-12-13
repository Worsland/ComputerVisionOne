"""Parcours court de vérification du système sur webcam, sans enregistrer la vidéo."""

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

try:
    from .contract import DISTRACTION, SOMNOLENCE, VISAGE_PERDU
except ImportError:
    from contract import DISTRACTION, SOMNOLENCE, VISAGE_PERDU


NO_ALERT = "NO_ALERT"
ALERT_STATES = {SOMNOLENCE, DISTRACTION}
RESULT_COLUMNS = (
    "session_id",
    "mode",
    "scenario",
    "expected",
    "observed_states",
    "face_seen",
    "outcome",
)


@dataclass(frozen=True)
class TestStep:
    """Consigne affichée pendant une étape du parcours guidé."""

    key: str
    title: str
    instruction: str
    expected_state: str
    duration_s: float = 8.0
    preparation_s: float = 3.0


TEST_STEPS = (
    TestStep(
        "normal", "Visage au repos", "Restez face à la caméra, yeux ouverts.", NO_ALERT
    ),
    TestStep(
        "blink", "Clignements", "Regardez la caméra et clignez naturellement.", NO_ALERT
    ),
    TestStep(
        "eyes_closed",
        "Yeux fermés",
        "Fermez les yeux et gardez-les fermés au moins 3 secondes.",
        SOMNOLENCE,
    ),
    TestStep(
        "short_glance",
        "Coup d'œil bref",
        "Regardez brièvement sur le côté, puis revenez face caméra.",
        NO_ALERT,
    ),
    TestStep(
        "head_turn",
        "Tête tournée",
        "Tournez la tête sur le côté et maintenez la position.",
        DISTRACTION,
    ),
    TestStep(
        "look_down",
        "Regard vers le bas",
        "Baissez le regard ou la tête et maintenez la position.",
        DISTRACTION,
    ),
)


class LiveTestSession:
    """Suit les consignes, compare les états détectés et écrit un résumé CSV."""

    def __init__(self, mode, results_path="reports/data/live_test_results.csv"):
        if mode not in {"ear", "cnn", "both"}:
            raise ValueError("mode doit être 'ear', 'cnn' ou 'both'")
        self.mode = mode
        self.results_path = Path(results_path)
        self.session_id = datetime.now(timezone.utc).isoformat()
        self.started = False
        self.finished = False
        self._step_index = 0
        self._step_started = None
        self._states_seen = set()
        self._face_seen = False
        self.results = []

    @property
    def current_step(self):
        if not self.started or self.finished:
            return None
        return TEST_STEPS[self._step_index]

    @property
    def passed_count(self):
        return sum(row["outcome"] == "PASS" for row in self.results)

    def start(self, t_s):
        """Démarre le parcours à l'instant de la première consigne."""
        if self.started:
            raise RuntimeError("le parcours live a déjà démarré")
        self.started = True
        self._step_started = float(t_s)

    def remaining_s(self, t_s):
        """Temps avant la fin de l'étape courante, ou None si le parcours est fini."""
        step = self.current_step
        if step is None:
            return None
        return max(0.0, self._step_started + step.duration_s - t_s)

    def preparation_remaining_s(self, t_s):
        """Compte à rebours avant l'action demandée."""
        step = self.current_step
        if step is None:
            return None
        return max(0.0, self._step_started + step.preparation_s - t_s)

    def update(self, result):
        """Ajoute l'observation courante et clôt les étapes arrivées à échéance."""
        if not self.started or self.finished:
            return

        t_s = result.t_s
        step = self.current_step
        step_end = self._step_started + step.duration_s
        active_start = self._step_started + step.preparation_s
        if active_start <= t_s <= step_end:
            self._states_seen.add(result.state)
            self._face_seen = self._face_seen or result.face_found

        while (
            not self.finished
            and t_s >= self._step_started + self.current_step.duration_s
        ):
            self._finish_step("completed")
            if not self.finished:
                self._step_started = step_end
                self._states_seen.clear()
                self._face_seen = False
                step = self.current_step
                step_end = self._step_started + step.duration_s

    def skip(self, t_s):
        """Passe l'étape courante sans lui attribuer de réussite ou d'échec."""
        if not self.started or self.finished:
            return
        self._finish_step("skipped")
        if not self.finished:
            self._step_started = float(t_s)
            self._states_seen.clear()
            self._face_seen = False

    def _finish_step(self, outcome):
        step = self.current_step
        if outcome == "completed":
            has_alert = bool(self._states_seen & ALERT_STATES)
            face_was_lost = VISAGE_PERDU in self._states_seen
            if step.expected_state == NO_ALERT:
                passed = self._face_seen and not has_alert and not face_was_lost
            else:
                passed = (
                    self._face_seen
                    and not face_was_lost
                    and step.expected_state in self._states_seen
                )
            outcome = "PASS" if passed else "FAIL"

        row = {
            "session_id": self.session_id,
            "mode": self.mode,
            "scenario": step.key,
            "expected": step.expected_state,
            "observed_states": "|".join(sorted(self._states_seen)),
            "face_seen": int(self._face_seen),
            "outcome": outcome,
        }
        self.results.append(row)
        self._append_result(row)

        self._step_index += 1
        if self._step_index >= len(TEST_STEPS):
            self.finished = True

    def _append_result(self, row):
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = (
            not self.results_path.exists() or self.results_path.stat().st_size == 0
        )
        with self.results_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
