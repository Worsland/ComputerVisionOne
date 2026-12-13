"""Alarme sonore : sons générés par le code (numpy), joués sans bloquer (pygame.mixer).

Utilisation :
    alarm = Alarm(cfg)                 # cfg = dict complet chargé depuis config.yaml
    ...
    alarm.update(result.state, result.t_s)   # à appeler à CHAQUE frame

`update` décide seule s'il faut jouer un son : un son différent pour la
somnolence (aigu, deux bips) et pour la distraction (grave, un bip), et jamais
deux sons à moins de `alarm.min_gap_s` secondes d'écart. Tant que l'état dure,
le son se répète toutes les `min_gap_s` secondes.
"""

import numpy as np

try:  # importé comme src.alarm (depuis main.py) ou lancé depuis src/
    from .contract import DISTRACTION, SOMNOLENCE
except ImportError:
    from contract import DISTRACTION, SOMNOLENCE


def make_beep(freq_hz, duration_s, repeats, volume, sample_rate):
    """Fabrique le son : `repeats` bips de `freq_hz` Hz, séparés par un court silence.

    Renvoie un tableau numpy int16 (format 16 bits attendu par pygame).
    """
    n = int(sample_rate * duration_s)
    t = np.arange(n) / sample_rate
    onde = np.sin(2 * np.pi * freq_hz * t)  # sinusoïde pure : le « bip »
    # Fondu d'entrée et de sortie de 10 ms : sans lui, le haut-parleur « claque »
    # au début et à la fin du son (coupure brutale de l'onde).
    fondu = min(int(0.010 * sample_rate), n // 2)
    enveloppe = np.ones(n)
    enveloppe[:fondu] = np.linspace(0, 1, fondu)
    enveloppe[n - fondu :] = np.linspace(1, 0, fondu)
    bip = onde * enveloppe
    silence = np.zeros(int(0.10 * sample_rate))  # 100 ms entre deux bips
    morceaux = []
    for i in range(repeats):
        morceaux.append(bip)
        if i < repeats - 1:
            morceaux.append(silence)
    son = np.concatenate(morceaux) * volume
    return (son * 32767).astype(np.int16)  # de [-1, 1] vers l'entier 16 bits


class Alarm:
    def __init__(self, cfg):
        c = cfg.get("alarm", {})
        self.min_gap_s = c.get("min_gap_s", 3.0)
        self.triggered = (
            []
        )  # journal des sons déclenchés : (t_s, état) ; utile pour les tests
        self._last_t = None  # instant du dernier son
        self._sounds = {}  # état -> objet pygame.mixer.Sound
        if not c.get("enabled", True):
            return  # muet : les décisions sont quand même enregistrées
        try:
            import pygame

            sr = c.get("sample_rate", 22050)
            # mono, 16 bits : cohérent avec make_beep
            pygame.mixer.init(frequency=sr, size=-16, channels=1)
            vol = c.get("volume", 0.6)
            for etat, cle, repeats in (
                (SOMNOLENCE, "somnolence", 2),
                (DISTRACTION, "distraction", 1),
            ):
                p = c.get(cle, {})
                onde = make_beep(
                    p.get("freq_hz", 880),
                    p.get("duration_s", 0.4),
                    p.get("repeats", repeats),
                    vol,
                    sr,
                )
                self._sounds[etat] = pygame.mixer.Sound(buffer=onde.tobytes())
        except (
            Exception
        ) as e:  # pas de carte son, pygame absent... : on continue sans son
            print(f"[alarm] audio indisponible, alarme muette : {e}")
            self._sounds = {}

    def update(self, state, t_s):
        """À appeler à chaque frame avec l'état courant et l'instant de la frame (secondes)."""
        if state not in (SOMNOLENCE, DISTRACTION):
            return  # état normal : silence
        if self._last_t is not None and t_s - self._last_t < self.min_gap_s:
            return  # trop tôt depuis le dernier son
        self._last_t = t_s
        self.triggered.append((t_s, state))
        if state in self._sounds:
            self._sounds[state].play()  # play() rend la main tout de suite

    def close(self):
        """Libère la carte son (à appeler en fin de programme)."""
        if self._sounds:
            import pygame

            pygame.mixer.quit()


if __name__ == "__main__":
    # Essai à l'oreille : `python src/alarm.py`
    import time

    a = Alarm({"alarm": {}})
    for etat in (DISTRACTION, SOMNOLENCE):
        print("son :", etat)
        a.update(etat, 0.0)
        a._last_t = None  # on remet à zéro pour jouer le second son tout de suite
        time.sleep(1.2)
    a.close()
