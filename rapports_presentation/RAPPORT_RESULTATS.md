# Résultats pour le rapport — Détection somnolence/distraction

> Généré le 13 décembre 2026. Tous les tests passent (96/96). FPS live : 50–75.

---

## 1. Données MRL Eye Dataset

| Split | Sujets | Images | % images | % fermés | % lunettes |
|-------|--------|--------|----------|----------|------------|
| Train | 25 | 58 651 | 69 % | 46 % | 28 % |
| Val   | 7  | 13 447 | 16 % | 61 % | 28 % |
| Test  | 5  | 12 499 | 15 % | 50 % | 28 % |
| **Total** | **37** | **84 597** | **100 %** | — | — |

- **Split par sujet** : aucun sujet partagé entre splits (garde-fou `assert` dans `make_splits.py`)
- **Capteurs** : capteur 3 absent de la validation (2,8 % train, 9 % test) → pas de pénalité ajoutée
- **Images** : yeux recadrés, gris, 67–88 px → redimensionnées à 32×32 pour le CNN
- **Étiquette** : `closed = 1` = œil fermé (champ 5 du nom de fichier = 0)

---

## 2. CNN — Entraînement

| Variante | Époques | Val Loss | Val Acc | Val AUC | Val Precision | Val Recall | Val F1 |
|----------|---------|----------|---------|---------|---------------|------------|--------|
| Sans aug | 20–21 (early stop) | 0.105 | 95.93 % | 0.9938 | 97.04 % | 96.30 % | 96.67 % |
| Avec aug | 15 (best) | ~0.10 | 95.9 % | 0.993 | 97.0 % | 96.3 % | 96.7 % |

- **Architecture** : 3 blocs Conv(16/32/64)+MaxPool, Dropout 0.4, Dense(64), Sigmoid → 39 809 params
- **Optimiseur** : Adam 1e-3, `binary_crossentropy`, `class_weight` (équilibrage 46/54 %)
- **Callbacks** : EarlyStopping(patience=5, restore_best_weights), ModelCheckpoint
- **Modèles sauvegardés** : `models/eye_cnn.keras` (aug), `eye_cnn_noaug.keras`, `eye_cnn_aug.keras`

---

## 3. CNN — Évaluation Test (seuil calibré 0.37784636 pour rappel ≥ 97 % sur val)

| Métrique | Valeur |
|----------|--------|
| **Accuracy** | 94.46 % |
| **Precision** | 97.21 % |
| **Recall (rappel)** | **91.64 %** |
| **F1** | 94.34 % |
| **AUC** | 0.9929 |
| **Inférence** | 11.3 ms/image (image unique, pas batch) |

**Matrice de confusion (test, n=12 499)**
| | Prédit Ouvert | Prédit Fermé |
|---|---|---|
| **Vrai Ouvert** | TN = 6 028 | FP = 166 |
| **Vrai Fermé** | FN = 527 | TP = 5 778 |

**Par capteur (test)**
| Capteur | Images | Accuracy | Precision | Recall | F1 |
|---------|--------|----------|-----------|--------|----|
| 1 | 9 764 | 92.9 % | 97.1 % | 91.2 % | 94.0 % |
| 2 | 1 614 | 99.9 % | 100 % | 97.7 % | 98.8 % |
| 3 | 1 121 | 99.8 % | 99.3 % | **100 %** | 99.7 % |

**Par lunettes (test)**
| Lunettes | Images | Accuracy | Recall | F1 |
|----------|--------|----------|--------|----|
| Sans (0) | 8 985 | 98.3 % | 98.6 % | 97.8 % |
| Avec (1) | 3 514 | 84.6 % | 83.3 % | 89.8 % |

> ⚠️ Les erreurs se concentrent sur les sujets portant lunettes (ex. s0006 : recall 62.8 %) — à mentionner dans l'analyse d'échecs.

---

## 4. Calibration du seuil

| Choix | Seuil | Recall (val) | Precision (val) | F1 (val) |
|-------|-------|--------------|-----------------|----------|
| Défaut 0.5 | 0.5 | 96.30 % | 97.04 % | 96.67 % |
| **Calibré (cible 97 %)** | **0.37784636** | **97.00 %** | 96.32 % | 96.66 % |

- Sélection **uniquement sur la validation** (jamais sur le test)
- Méthode : `precision_recall_curve`, seuil le plus haut atteignant le rappel cible

---

## 5. Parcours Live Guidé (17 nov 2026) — Webcam réelle

### Mode EAR (géométrique)

| Scénario | Attendu | Observé | Résultat |
|----------|---------|---------|----------|
| Normal | NO_ALERT | NORMAL | ✅ PASS |
| Clignement | NO_ALERT | NORMAL | ⏭️ Skipped |
| Yeux fermés 3s | SOMNOLENCE | NORMAL \| SOMNOLENCE | ⏭️ Skipped |
| Coup d'œil bref | NO_ALERT | NORMAL | ✅ PASS |
| Tête tournée | DISTRACTION | — (face_seen=0) | ⏭️ Skipped |
| Regard vers le bas | DISTRACTION | DISTRACTION \| NORMAL \| SOMNOLENCE | ✅ PASS |

### Mode CNN (deep learning)

| Scénario | Attendu | Observé | Résultat |
|----------|---------|---------|----------|
| Normal | NO_ALERT | NORMAL | ✅ PASS |
| Clignement | NO_ALERT | NORMAL | ✅ PASS |
| Yeux fermés 3s | SOMNOLENCE | NORMAL \| SOMNOLENCE | ✅ PASS |
| Coup d'œil bref | NO_ALERT | NORMAL | ✅ PASS |
| Tête tournée | DISTRACTION | NORMAL | ❌ FAIL |
| Regard vers le bas | DISTRACTION | DISTRACTION \| NORMAL | ✅ PASS |

**Bilan** : CNN 5/6 PASS (échec sur `head_turn`), EAR partiel. FPS mesuré : **50–75**.

---

## 6. Pipeline Mock (tests synthétiques, 8 scénarios, 564 frames)

| Alerte | Événements | Détectés | Manqués | Alertes | Fausses | Rappel | Précision | F1 | Délai moyen |
|--------|------------|----------|---------|---------|---------|--------|-----------|----|-------------|
| Somnolence | 1 | 1 | 0 | 1 | 0 | **1.0** | **1.0** | **1.0** | 2.00 s |
| Distraction | 2 | 2 | 0 | 2 | 0 | **1.0** | **1.0** | **1.0** | 2.00 s |
| Bâillement | 1 | 1 | 0 | 1 | 0 | **1.0** | **1.0** | **1.0** | 1.47 s |

- **Tolérance** : 1.0 s | **Fusion** : 0.5 s
- Aucun visage perdu non géré dans les scénarios normaux
- Validation de la machine à états : lissage 5 frames, hystérésis, durée min 2 s

---

## 7. Figures pour le rapport (dans `reports/figures/`)

| Fichier | Description | Utilisation suggérée |
|---------|-------------|----------------------|
| `mrl_exemples.png` | 12 exemples MRL (6 ouverts, 6 fermés) | § Données / Exploration |
| `mrl_exploration.png` | Distribution classes, images/sujet, éclairage par split | § Données / Exploration |
| `cnn_curves.png` | Loss & Accuracy train/val (sans aug) | § CNN / Entraînement |
| `cnn_curves_aug.png` | Loss & Accuracy train/val (avec aug) | § CNN / Entraînement (comparaison) |
| `confusion_eye_cnn_test.png` | Matrice de confusion test (seuil calibré) | § CNN / Évaluation |
| `confusion_eye_cnn_val.png` | Matrice de confusion val (seuil 0.5) | § CNN / Calibration |
| `roc_eye_cnn_test.png` | Courbe ROC test (AUC=0.993) | § CNN / Évaluation |
| `roc_eye_cnn_val.png` | Courbe ROC val (AUC=0.994) | § CNN / Évaluation |
| `erreurs_eye_cnn_test.png` | 10 FP + 10 FN les plus confiants (test) | § Analyse des échecs |
| `erreurs_eye_cnn_val.png` | 10 FP + 10 FN les plus confiants (val) | § Analyse des échecs |

> Les versions `_noaug_*` existent pour la comparaison avec/sans augmentation.

---

## 8. Configuration clé (`configs/config.yaml`)

```yaml
preprocessing:
  width: 640
  denoise: gaussian
  clahe: true
  clahe_clip: 2.0
  clahe_grid: 8

ear:
  threshold: 0.21          # À calibrer sur vidéos
  hysteresis: 0.02
  smoothing_frames: 5

mar:
  threshold: 0.6
  yawn_min_s: 1.5

head_pose:
  yaw_max_deg: 30
  pitch_min_deg: -20
  ear_valid_yaw_deg: 35

timing:
  drowsy_closed_s: 2.0
  distraction_s: 2.0
  face_lost_s: 2.0
  perclos_window_s: 60
  blink_min_s: 0.1
  blink_max_s: 0.4

cnn:
  model_path: models/eye_cnn.keras
  input_size: 32
  threshold: 0.37784636
  crop_scale: 1.8
  use_clahe: false

alarm:
  enabled: true
  min_gap_s: 3.0
  somnolence: {freq_hz: 880, duration_s: 0.4, repeats: 2}
  distraction: {freq_hz: 440, duration_s: 0.25, repeats: 1}
```

---

## 9. Commandes de validation (pour la soutenance)

```bash
# Tests unitaires (96 tests)
python -m pytest tests -q

# Pipeline mock complet
python tools/mock_results.py --check
python src/export_frame_scores.py --mock --out reports/data/frame_scores_mock.csv --mode both
python src/evaluate_events.py --mock --scores reports/data/frame_scores_mock.csv --by all

# Démo live (nécessite webcam)
python main.py --source 0 --guided-test
```

---

## 10. Livrables attendus

| Élément | Statut |
|---------|--------|
| Code source + `requirements.txt` | ✅ Prêt |
| Figures (15 PNG) | ✅ Dans `reports/figures/` |
| Modèles CNN (3 variantes) | ✅ Dans `models/` |
| Splits MRL + listes fichiers | ✅ Dans `data/processed/` |
| Docs méthodes | ✅ Dans `docs/` |
| **Rapport PDF (6–10 pages)** | ⬜ À rédiger |
| **Diapositives soutenance** | ⬜ À préparer |
| **Vidéo de secours démo** | ⬜ À enregistrer |