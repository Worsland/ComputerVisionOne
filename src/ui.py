"""Interface : dessine l'état du conducteur sur la frame (OpenCV).

    frame = ui.draw(frame, result, cfg)

`result` est un FrameResult (voir contract.py). `cfg` est le dict complet de
config.yaml (facultatif : des valeurs par défaut existent). Ce module ne lit
aucune touche : c'est main.py qui le fait (q, m, c).

Attention : les polices d'OpenCV ne savent pas écrire les accents (« é » devient
« ? »). Tous les textes passent donc par _ascii(), qui les écrit sans accents.
"""

import unicodedata

import cv2
import numpy as np

try:  # importé comme src.ui (depuis main.py) ou lancé depuis src/
    from .contract import (
        DISTRACTION,
        LEFT_EYE,
        MOUTH,
        NORMAL,
        RIGHT_EYE,
        SOMNOLENCE,
        VISAGE_PERDU,
    )
except ImportError:
    from contract import (
        DISTRACTION,
        LEFT_EYE,
        MOUTH,
        NORMAL,
        RIGHT_EYE,
        SOMNOLENCE,
        VISAGE_PERDU,
    )

# Couleurs par défaut (BGR, format OpenCV) ; surchargées par cfg["ui"]["colors_bgr"]
COULEURS = {
    NORMAL: (0, 200, 0),
    SOMNOLENCE: (0, 0, 255),
    DISTRACTION: (0, 140, 255),
    VISAGE_PERDU: (128, 128, 128),
}
LIBELLES = {
    NORMAL: "NORMAL",
    SOMNOLENCE: "SOMNOLENCE SUSPECTEE",
    DISTRACTION: "DISTRACTION SUSPECTEE",
    VISAGE_PERDU: "VISAGE PERDU",
}
BANDEAUX = {
    SOMNOLENCE: "ALERTE : SOMNOLENCE",
    DISTRACTION: "ATTENTION : DISTRACTION",
    VISAGE_PERDU: "VISAGE NON DETECTE",
}
CLE_CFG = {
    NORMAL: "normal",
    SOMNOLENCE: "somnolence",
    DISTRACTION: "distraction",
    VISAGE_PERDU: "visage_perdu",
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _ascii(s):
    """Supprime les accents : 'Prévention' -> 'Prevention'."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def _texte(img, s, org, taille, couleur, epaisseur=1):
    """Écrit un texte avec un contour noir : lisible sur fond clair comme sombre."""
    s = _ascii(s)
    cv2.putText(img, s, org, FONT, taille, (0, 0, 0), epaisseur + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, taille, couleur, epaisseur, cv2.LINE_AA)


def _fond(img, x0, y0, x1, y1, couleur=(0, 0, 0), alpha=0.55):
    """Rectangle semi-transparent (on mélange la zone avec la couleur)."""
    x0, y0 = max(x0, 0), max(y0, 0)
    roi = img[y0:y1, x0:x1]
    if roi.size:
        cv2.addWeighted(np.full_like(roi, couleur), alpha, roi, 1 - alpha, 0, dst=roi)


def _jauge(img, x, y, largeur, hauteur, valeur, vmax, seuil, couleur, k):
    """Barre horizontale proportionnelle à `valeur` (0..vmax), avec un trait au `seuil`."""
    cv2.rectangle(img, (x, y), (x + largeur, y + hauteur), (90, 90, 90), 1)
    if valeur is not None:
        rempli = int(largeur * min(max(valeur / vmax, 0.0), 1.0))
        cv2.rectangle(img, (x, y), (x + rempli, y + hauteur), couleur, -1)
    if seuil is not None:
        sx = x + int(largeur * min(seuil / vmax, 1.0))
        cv2.line(
            img, (sx, y - 3), (sx, y + hauteur + 3), (255, 255, 255), max(1, int(k))
        )


def _fmt(v, nd=2, unite=""):
    return "--" if v is None else f"{v:.{nd}f}{unite}"


def draw(frame, result, cfg=None):
    """Dessine l'interface sur `frame` (modifiée sur place) et la renvoie."""
    cfg = cfg or {}
    ui = cfg.get("ui", {})
    h, w = frame.shape[:2]
    k = w / 640.0  # tout est dimensionné pour 640 px de large
    etat = result.state
    couleurs = {
        **COULEURS,
        **{
            e: tuple(ui.get("colors_bgr", {}).get(c, COULEURS[e]))
            for e, c in CLE_CFG.items()
        },
    }
    couleur = couleurs.get(etat, COULEURS[NORMAL])

    # ---- 1. Boîte du visage + contours des yeux et de la bouche
    lm = result.landmarks
    if lm is not None:
        x0, y0 = lm.min(axis=0).astype(int) - int(10 * k)
        x1, y1 = lm.max(axis=0).astype(int) + int(10 * k)
        cv2.rectangle(frame, (x0, y0), (x1, y1), couleur, max(2, int(2 * k)))
        if ui.get("show_landmarks", True):
            for idx in (RIGHT_EYE, LEFT_EYE):  # p1..p6 forment une boucle fermée
                cv2.polylines(
                    frame,
                    [lm[idx].astype(np.int32)],
                    True,
                    (255, 200, 0),
                    1,
                    cv2.LINE_AA,
                )
            bouche = np.array(
                [lm[MOUTH[c]] for c in ("left", "top", "right", "bottom")], np.int32
            )
            cv2.polylines(frame, [bouche], True, (255, 0, 200), 1, cv2.LINE_AA)

    # ---- 2. Bandeau d'alerte clignotant (haut de l'image)
    hb = int(48 * k)
    if etat in BANDEAUX:
        hz = ui.get("banner_blink_hz", 2.0)
        allume = (
            etat == VISAGE_PERDU or int(result.t_s * hz * 2) % 2 == 0
        )  # clignote, sauf visage perdu
        if allume:
            cv2.rectangle(frame, (0, 0), (w, hb), couleur, -1)
            txt, tc = BANDEAUX[etat], (255, 255, 255)
        else:
            cv2.rectangle(
                frame, (0, 0), (w, hb), couleur, max(2, int(3 * k))
            )  # phase « éteinte » : contour seul
            txt, tc = BANDEAUX[etat], couleur
        (tw, _), _ = cv2.getTextSize(_ascii(txt), FONT, 0.9 * k, 2)
        _texte(frame, txt, ((w - tw) // 2, int(hb * 0.68)), 0.9 * k, tc, 2)

    # ---- 3. Panneau d'indicateurs (haut gauche, sous le bandeau)
    px, py, pw, ph = int(8 * k), hb + int(8 * k), int(250 * k), int(198 * k)
    _fond(frame, px, py, px + pw, py + ph)
    pas = int(19 * k)
    y = py + pas
    _texte(frame, LIBELLES.get(etat, etat), (px + 6, y), 0.55 * k, couleur, 2)
    lignes = [
        f"EAR {_fmt(result.ear)}",
        f"MAR {_fmt(result.mar)}",
        f"Yaw {_fmt(result.yaw, 0, ' deg')}   Pitch {_fmt(result.pitch, 0, ' deg')}",
        f"PERCLOS {_fmt(result.perclos)}",
        f"Fermeture {result.closed_duration_s:.1f} s",
        f"Clignements/min {result.blink_count_per_min}   moy {_fmt(result.blink_mean_duration_s, 2, ' s')}",
        f"Baillements/min {result.yawns_per_min}",
        f"Mode {result.mode.upper()}"
        + (f"   CNN {_fmt(result.cnn_prob)}" if result.cnn_prob is not None else ""),
    ]
    for i, ligne in enumerate(lignes):
        _texte(frame, ligne, (px + 6, y + pas * (i + 1)), 0.45 * k, (255, 255, 255))
    # Jauges EAR et MAR à droite des deux premières lignes, avec le seuil en blanc
    gx, gl, gh = px + int(150 * k), int(90 * k), int(8 * k)
    _jauge(
        frame,
        gx,
        y + pas - int(9 * k),
        gl,
        gh,
        result.ear,
        0.40,
        cfg.get("ear", {}).get("threshold"),
        couleur,
        k,
    )
    _jauge(
        frame,
        gx,
        y + 2 * pas - int(9 * k),
        gl,
        gh,
        result.mar,
        1.0,
        cfg.get("mar", {}).get("threshold"),
        (255, 0, 200),
        k,
    )

    # ---- 4. FPS (haut droite) et mention légale (bas)
    _texte(
        frame,
        f"{result.fps:.0f} FPS",
        (w - int(95 * k), hb + int(24 * k)),
        0.6 * k,
        (255, 255, 255),
        2,
    )
    _fond(frame, 0, h - int(24 * k), w, h)
    _texte(
        frame,
        ui.get("disclaimer", "Prototype d'aide a la prevention - non certifie"),
        (int(8 * k), h - int(8 * k)),
        0.45 * k,
        (255, 255, 255),
    )
    return frame


def draw_guided_overlay(frame, lines):
    """Affiche les consignes du test live sans masquer l'essentiel de la frame."""
    h, w = frame.shape[:2]
    k = w / 640.0
    line_height = max(20, int(25 * k))
    margin = max(6, int(8 * k))
    panel_height = line_height * len(lines) + 2 * margin
    y0 = max(0, h - panel_height - int(30 * k))
    _fond(frame, int(8 * k), y0, w - int(8 * k), y0 + panel_height, alpha=0.78)
    for index, line in enumerate(lines):
        color = (0, 230, 255) if index == 0 else (255, 255, 255)
        _texte(
            frame,
            line,
            (int(16 * k), y0 + margin + line_height * (index + 1) - int(5 * k)),
            0.52 * k,
            color,
            1,
        )
    return frame
