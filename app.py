#!/usr/bin/env python
"""Demo web app for driver monitoring — upload image/video, get annotated result."""
from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template_string, request, jsonify

# Ensure src is on path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pipeline import Pipeline
from preprocessing import preprocess
from ui import draw
from contract import FrameResult

app = Flask(__name__)
MAX_UPLOAD_MB = 200
MAX_ANNOTATED_S = 30
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024

# Load pipeline once at startup
CFG_PATH = Path(__file__).resolve().parent / "configs" / "config.yaml"
import yaml
CFG = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
MODES = ('ear', 'cnn', 'both')

def make_pipeline(mode: str) -> Pipeline:
    """Pipeline neuf pour chaque requête : ni état ni timestamps partagés."""
    return Pipeline(CFG, mode=mode)

def close_pipeline(pipe) -> None:
    close = getattr(pipe, 'close', None)
    if callable(close):
        close()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Driver Monitoring Demo</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
  * { box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; min-height: 100vh; background: #f5f5f5; }
  .container { max-width: 1000px; margin: 0 auto; padding: 24px; }
  h1 { font-size: 1.8rem; font-weight: 600; color: #1a1a2e; margin-bottom: 0.5rem; }
  .subtitle { color: #666; margin-bottom: 2rem; }
  .card { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 24px; }
  .card h2 { font-size: 1.2rem; margin: 0 0 1rem; color: #333; }
  .drop-zone { border: 2px dashed #ccc; border-radius: 8px; padding: 40px 20px; text-align: center; cursor: pointer; transition: all 0.2s; background: #fafafa; }
  .drop-zone:hover, .drop-zone.dragover { border-color: #3b82f6; background: #eff6ff; }
  .drop-zone p { margin: 8px 0; color: #666; }
  .drop-zone input { display: none; }
  .mode-select { display: flex; gap: 12px; margin-bottom: 16px; flex-wrap: wrap; }
  .mode-btn { padding: 10px 20px; border: 2px solid #e5e7eb; background: white; border-radius: 8px; cursor: pointer; font-weight: 500; transition: all 0.2s; }
  .mode-btn.active { border-color: #3b82f6; background: #3b82f6; color: white; }
  .mode-btn:hover:not(.active) { border-color: #9ca3af; }
  .result-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }
  .result-panel { display: none; }
  .result-panel.visible { display: block; animation: fadeIn 0.3s; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
  .image-wrapper { position: relative; border-radius: 8px; overflow: hidden; background: #f0f0f0; aspect-ratio: 16/9; }
  .image-wrapper img, .image-wrapper video { width: 100%; height: 100%; object-fit: contain; display: block; }
  .canvas-overlay { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; }
  .state-badge { display: inline-block; padding: 6px 14px; border-radius: 20px; font-weight: 600; font-size: 0.85rem; margin-top: 12px; }
  .state-normal { background: #dcfce7; color: #166534; }
  .state-somnolence { background: #fee2e2; color: #991b1b; }
  .state-distraction { background: #ffedd5; color: #9a3412; }
  .state-visage-perdu { background: #f3f4f6; color: #374151; }
  .metrics { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 12px; font-size: 0.85rem; }
  .metric { background: #f9fafb; padding: 8px 12px; border-radius: 6px; }
  .metric-label { color: #6b7280; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.5px; }
  .metric-value { font-weight: 600; color: #111827; }
  .video-controls { margin-top: 12px; display: flex; gap: 8px; align-items: center; }
  .btn { padding: 8px 16px; border: none; border-radius: 6px; cursor: pointer; font-weight: 500; }
  .btn-primary { background: #3b82f6; color: white; }
  .btn-secondary { background: #e5e7eb; color: #374151; }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .progress { width: 100%; height: 4px; background: #e5e7eb; border-radius: 2px; overflow: hidden; margin: 12px 0; display: none; }
  .progress.visible { display: block; }
  .progress-bar { height: 100%; background: #3b82f6; width: 0%; transition: width 0.3s; }
  .progress.visible .progress-bar { width: 35%; animation: slide 1.2s infinite ease-in-out; }
  @keyframes slide { from { transform: translateX(-100%); } to { transform: translateX(300%); } }
  .chart-box { position: relative; height: 240px; }
.footer { text-align: center; color: #9ca3af; font-size: 0.8rem; margin-top: 2rem; }
  .alert-banner { background: #fef3c7; border: 1px solid #fcd34d; color: #92400e; padding: 12px 16px; border-radius: 8px; margin-bottom: 16px; font-size: 0.85rem; }
</style>
</head>
<body>
<div class="container">
  <h1>🚗 Driver Monitoring Demo</h1>
  <p class="subtitle">Upload an image or video to detect drowsiness and distraction in real-time</p>

  <div class="alert-banner">
    ⚠️ <strong>Prototype d'aide à la prévention</strong> — Non certifié pour la sécurité automobile. Résultats indicatifs seulement.
  </div>

  <div class="card">
    <h2>Mode de détection</h2>
    <div class="mode-select">
      <button class="mode-btn active" data-mode="ear">EAR (géométrique)</button>
      <button class="mode-btn" data-mode="cnn">CNN (deep learning)</button>
      <button class="mode-btn" data-mode="both">EAR + CNN</button>
    </div>

    <div class="drop-zone" id="dropZone">
      <input type="file" id="fileInput" accept="image/*,video/*">
      <p><strong>Glissez-déposez</strong> une image ou vidéo ici</p>
      <p>ou cliquez pour parcourir (max {{ max_mb }} Mo)</p>
      <p style="font-size: 0.85rem; color: #9ca3af;">Formats: JPG, PNG, MP4, WebM, MOV</p>
    </div>
    <div class="progress" id="progress"><div class="progress-bar" id="progressBar"></div></div>
  </div>

  <div class="result-grid">
    <!-- Image result -->
    <div class="result-panel visible" id="imageResult">
      <div class="card">
        <h2>Résultat image</h2>
        <div class="image-wrapper">
          <img id="resultImage" src="" alt="Annotated result" style="display:none;">
          <canvas id="overlayCanvas" class="canvas-overlay" style="display:none;"></canvas>
        </div>
        <span class="state-badge state-normal" id="stateBadge">En attente...</span>
        <div class="metrics" id="metrics">
          <div class="metric"><div class="metric-label">EAR</div><div class="metric-value" id="mEar">—</div></div>
          <div class="metric"><div class="metric-label">MAR</div><div class="metric-value" id="mMar">—</div></div>
          <div class="metric"><div class="metric-label">Yaw</div><div class="metric-value" id="mYaw">—</div></div>
          <div class="metric"><div class="metric-label">Pitch</div><div class="metric-value" id="mPitch">—</div></div>
          <div class="metric"><div class="metric-label">Fermeture</div><div class="metric-value" id="mClosed">—</div></div>
          <div class="metric"><div class="metric-label">PERCLOS</div><div class="metric-value" id="mPerclos">—</div></div>
          <div class="metric"><div class="metric-label">Mode</div><div class="metric-value" id="mMode">—</div></div>
          <div class="metric"><div class="metric-label">CNN prob</div><div class="metric-value" id="mCnn">—</div></div>
        </div>
      </div>
    </div>

    <!-- Video result -->
    <div class="result-panel" id="videoResult">
      <div class="card">
        <h2>Résultat vidéo</h2>
        
        <div class="video-controls">
          <button class="btn btn-primary" id="processVideoBtn" disabled>Traiter la vidéo</button>
          <label style="display:flex;align-items:center;gap:6px;font-size:0.85rem;color:#374151;cursor:pointer;">
            <input type="checkbox" id="returnAnnotated" checked style="width:16px;height:16px;"> Vidéo annotée (⚠️ plus lent, max 30s)
          </label>
          <span id="videoStatus" style="font-size:0.85rem;color:#666;"></span>
        </div>

        <!-- Aperçu de la vidéo envoyée -->
        <video id="resultVideo" controls muted style="display:none;width:100%;max-height:360px;margin-top:12px;"></video>
        
        <!-- Annotated video player -->
        <div class="image-wrapper" id="videoContainer" style="display:none;">
          <video id="videoPlayer" controls></video>
        </div>
        
        <span class="state-badge state-normal" id="videoStateBadge">En attente...</span>
        <div class="metrics" id="videoMetrics">
          <div class="metric"><div class="metric-label">Frames traitées</div><div class="metric-value" id="vFrames">0</div></div>
          <div class="metric"><div class="metric-label">FPS moyen</div><div class="metric-value" id="vFps">—</div></div>
          <div class="metric"><div class="metric-label">PERCLOS</div><div class="metric-value" id="vPerclos">—</div></div>
          <div class="metric"><div class="metric-label">Taux visage détecté</div><div class="metric-value" id="vFaceRate">—</div></div>
          <div class="metric"><div class="metric-label">Durée max yeux fermés</div><div class="metric-value" id="vClosedDur">—</div></div>
          <div class="metric"><div class="metric-label">Alertes somnolence</div><div class="metric-value" id="vSomn">0</div></div>
          <div class="metric"><div class="metric-label">Alertes distraction</div><div class="metric-value" id="vDist">0</div></div>
        </div>
        
        <!-- Charts -->
        <div class="result-grid" style="margin-top:20px;">
          <div class="card" style="min-height:300px;">
            <h3>EAR au cours du temps</h3>
            <div class="chart-box"><canvas id="earChart"></canvas></div>
          </div>
          <div class="card" style="min-height:300px;">
            <h3>MAR au cours du temps</h3>
            <div class="chart-box"><canvas id="marChart"></canvas></div>
          </div>
          <div class="card" style="min-height:300px;">
            <h3>CNN prob. yeux fermés</h3>
            <div class="chart-box"><canvas id="cnnChart"></canvas></div>
          </div>
          <div class="card" style="min-height:300px;">
            <h3>PERCLOS fenêtre glissante</h3>
            <div class="chart-box"><canvas id="perclosChart"></canvas></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <p class="footer">Détection de somnolence et distraction du conducteur — Projet INFO-CV401</p>
</div>

<script>
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const progress = document.getElementById('progress');
const progressBar = document.getElementById('progressBar');
const imageResult = document.getElementById('imageResult');
const videoResult = document.getElementById('videoResult');
const resultImage = document.getElementById('resultImage');
const overlayCanvas = document.getElementById('overlayCanvas');
const resultVideo = document.getElementById('resultVideo');
const stateBadge = document.getElementById('stateBadge');
const videoStateBadge = document.getElementById('videoStateBadge');
const metricsEl = document.getElementById('metrics');
const videoMetrics = document.getElementById('videoMetrics');
const processVideoBtn = document.getElementById('processVideoBtn');
const videoStatus = document.getElementById('videoStatus');
const videoContainer = document.getElementById('videoContainer');
const videoPlayer = document.getElementById('videoPlayer');

const MAX_MB = {{ max_mb }};
let currentMode = 'ear';
let uploadedFile = null;
let videoFrames = [];

// Mode selection
document.querySelectorAll('.mode-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentMode = btn.dataset.mode;
    // Relance l'image avec le nouveau mode
    if (uploadedFile && !isVideoFile(uploadedFile)) processImage(uploadedFile);
  });
});

// Drag & drop
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(evt => {
  dropZone.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); });
});
['dragenter', 'dragover'].forEach(evt => dropZone.addEventListener(evt, () => dropZone.classList.add('dragover')));
['dragleave', 'drop'].forEach(evt => dropZone.addEventListener(evt, () => dropZone.classList.remove('dragover')));
dropZone.addEventListener('drop', e => handleFile(e.dataTransfer.files[0]));
dropZone.addEventListener('click', () => { fileInput.value = ''; fileInput.click(); });
fileInput.addEventListener('click', e => e.stopPropagation());
fileInput.addEventListener('change', e => handleFile(e.target.files[0]));

function isVideoFile(file) {
  // file.type est parfois vide (.mkv, .avi) : on regarde aussi l'extension
  return file.type.startsWith('video/') || /\\.(mp4|webm|mov|avi|mkv|m4v)$/i.test(file.name);
}

async function readJson(resp) {
  try { return await resp.json(); }
  catch (e) { throw new Error(`Réponse invalide du serveur (HTTP ${resp.status}), voir le terminal`); }
}

function handleFile(file) {
  if (!file) return;
  if (file.size > MAX_MB * 1024 * 1024) {
    alert(`Fichier trop volumineux (${(file.size / 1048576).toFixed(1)} Mo, max ${MAX_MB} Mo)`);
    return;
  }
  uploadedFile = file;
  const isVideo = isVideoFile(file);
  imageResult.classList.toggle('visible', !isVideo);
  videoResult.classList.toggle('visible', isVideo);
  processVideoBtn.disabled = false;
  videoStatus.textContent = `Prêt: ${file.name} (${(file.size/1048576).toFixed(1)} Mo)`;
  
  if (isVideo) {
    // Réinitialise les résultats de la vidéo précédente
    ['vFrames', 'vSomn', 'vDist'].forEach(id => document.getElementById(id).textContent = '0');
    document.getElementById('vFps').textContent = '—';
    videoStateBadge.textContent = 'En attente...';
    videoContainer.style.display = 'none';
    if (resultVideo.src) URL.revokeObjectURL(resultVideo.src);
    const url = URL.createObjectURL(file);
    resultVideo.src = url;
    resultVideo.style.display = 'block';
    resultVideo.onloadedmetadata = () => {
      videoStatus.textContent += ` · ${resultVideo.videoWidth}×${resultVideo.videoHeight} · ${resultVideo.duration.toFixed(1)}s`;
    };
  } else {
    processImage(file);
  }
}

async function processImage(file) {
  showProgress(true);
  const formData = new FormData();
  formData.append('file', file);
  formData.append('mode', currentMode);

  try {
    const resp = await fetch('/process_image', { method: 'POST', body: formData });
    const data = await readJson(resp);
    if (data.error) throw new Error(data.error);
    showResult(data);
  } catch (err) {
    alert('Erreur: ' + err.message);
  } finally {
    showProgress(false);
  }
}

async function processVideo() {
  if (!uploadedFile) return;
  processVideoBtn.disabled = true;
  videoStatus.textContent = 'Traitement en cours...';
  showProgress(true);

  const formData = new FormData();
  formData.append('file', uploadedFile);
  formData.append('mode', currentMode);
  formData.append('return_annotated', document.getElementById('returnAnnotated').checked);

  try {
    const resp = await fetch('/process_video', { method: 'POST', body: formData });
    const data = await readJson(resp);
    if (data.error) throw new Error(data.error);
    showVideoResult(data);
  } catch (err) {
    alert('Erreur: ' + err.message);
    processVideoBtn.disabled = false;
  } finally {
    showProgress(false);
  }
}

processVideoBtn.addEventListener('click', processVideo);

function showProgress(show) {
  progress.classList.toggle('visible', show);
}

function showResult(data) {
  // Show annotated image
  resultImage.src = 'data:image/jpeg;base64,' + data.image_base64;
  resultImage.style.display = 'block';
  
  // Update state badge
  stateBadge.textContent = data.state.replace('_SUSPECTEE', ' SUSPECTÉE').replace(/_/g, ' ');
  stateBadge.className = 'state-badge ' + getStateClass(data.state);
  
  // Update metrics
  updateMetrics(data);
}

function showVideoResult(data) {
  videoStatus.textContent = `Terminé: ${data.frames_processed} frames, ${data.avg_fps.toFixed(1)} FPS moyen (traitement: ${(data.frames_processed / data.avg_fps).toFixed(1)}s)` +
    (data.video_warning ? ` · ⚠️ ${data.video_warning}` : '');
  processVideoBtn.disabled = false;
  
  // Overall state based on rates
  const somnRate = (data.somnolence_rate * 100).toFixed(1);
  const distRate = (data.distraction_rate * 100).toFixed(1);
  const perclos = (data.perclos * 100).toFixed(1);
  videoStateBadge.textContent = `PERCLOS: ${perclos}% | Somnolence: ${somnRate}% | Distraction: ${distRate}%`;
  videoStateBadge.className = 'state-badge ' + 
    (data.somnolence_rate > 0.1 ? 'state-somnolence' : data.distraction_rate > 0.1 ? 'state-distraction' : 'state-normal');
  
  document.getElementById('vFrames').textContent = data.frames_processed;
  document.getElementById('vFps').textContent = data.avg_fps.toFixed(1);
  document.getElementById('vSomn').textContent = data.somnolence_alerts;
  document.getElementById('vDist').textContent = data.distraction_alerts;
  document.getElementById('vPerclos').textContent = perclos + '%';
  document.getElementById('vFaceRate').textContent = (data.face_detection_rate * 100).toFixed(1) + '%';
  document.getElementById('vClosedDur').textContent = data.total_closed_duration_s.toFixed(1) + 's';
  
  // Show annotated video if available
  if (data.annotated_video) {
    videoPlayer.src = 'data:video/mp4;base64,' + data.annotated_video;
    videoContainer.style.display = 'block';
    // La version annotée remplace l'aperçu original (sans cadres)
    resultVideo.pause();
    resultVideo.style.display = 'none';
  } else {
    videoContainer.style.display = 'none';
    resultVideo.style.display = 'block';
  }
  
  // Draw charts if frame_results available
  if (data.frame_results && data.frame_results.length > 0) {
    drawCharts(data.frame_results);
  }
}

function drawCharts(frameResults) {
  const times = frameResults.map(f => f.t);
  const ears = frameResults.map(f => f.ear !== null ? f.ear : null);
  const mars = frameResults.map(f => f.mar !== null ? f.mar : null);
  const cnnProbs = frameResults.map(f => f.cnn_prob !== null ? f.cnn_prob : null);
  const states = frameResults.map(f => f.state);
  const perclos = frameResults.map(f => f.perclos !== null ? f.perclos : null);
  
  // EAR chart
  drawChart('earChart', times, ears, 'EAR', 0.21);
  // MAR chart
  drawChart('marChart', times, mars, 'MAR', 0.6);
  // CNN prob chart
  drawChart('cnnChart', times, cnnProbs, 'CNN prob. yeux fermés', 0.38);
  // PERCLOS chart
  drawChart('perclosChart', times, perclos, 'PERCLOS (fenêtre glissante)', null);
}

function drawChart(canvasId, labels, data, label, threshold) {
  const ctx = document.getElementById(canvasId).getContext('2d');
  if (window[canvasId + 'Chart']) {
    window[canvasId + 'Chart'].destroy();
  }
  
  const colors = data.map((v, i) => v !== null ? 
    (label === 'EAR' && v < (threshold || 0.21) ? '#dc3545' :
     label === 'MAR' && v > (threshold || 0.6) ? '#fd7e14' :
     label === 'CNN prob. yeux fermés' && v > (threshold || 0.38) ? '#dc3545' :
     '#28a745') : 'rgba(0,0,0,0)');
  
  const datasets = [{
    label: label,
    data: data,
    borderColor: '#007bff',
    backgroundColor: colors,
    borderWidth: 1,
    pointRadius: 0,
    fill: false,
  }];
  
  if (threshold !== null) {
    datasets.push({
      label: 'Seuil',
      data: labels.map(() => threshold),
      borderColor: '#dc3545',
      borderWidth: 1,
      borderDash: [5, 5],
      pointRadius: 0,
      fill: false,
    });
  }
  
  window[canvasId + 'Chart'] = new Chart(ctx, {
    type: 'line',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: 'Temps (s)' } },
        y: { title: { display: true, text: label } }
      },
      plugins: { legend: { display: true } }
    }
  });
}

function updateMetrics(data) {
  const m = data.metrics;
  document.getElementById('mEar').textContent = m.ear !== null ? m.ear.toFixed(3) : '—';
  document.getElementById('mMar').textContent = m.mar !== null ? m.mar.toFixed(3) : '—';
  document.getElementById('mYaw').textContent = m.yaw !== null ? m.yaw.toFixed(1) + '°' : '—';
  document.getElementById('mPitch').textContent = m.pitch !== null ? m.pitch.toFixed(1) + '°' : '—';
  document.getElementById('mClosed').textContent = m.closed_duration_s !== null ? m.closed_duration_s.toFixed(1) + 's' : '—';
  document.getElementById('mPerclos').textContent = m.perclos !== null ? (m.perclos * 100).toFixed(1) + '%' : '—';
  document.getElementById('mMode').textContent = data.mode.toUpperCase();
  document.getElementById('mCnn').textContent = m.cnn_prob !== null ? m.cnn_prob.toFixed(3) : '—';
}

function getStateClass(state) {
  switch (state) {
    case 'NORMAL': return 'state-normal';
    case 'SOMNOLENCE_SUSPECTEE': return 'state-somnolence';
    case 'DISTRACTION_SUSPECTEE': return 'state-distraction';
    case 'VISAGE_PERDU': return 'state-visage-perdu';
    default: return 'state-normal';
  }
}
</script>
</body>
</html>
"""

@app.errorhandler(413)
def too_large(_e):
    return jsonify({'error': f'Fichier trop volumineux (max {MAX_UPLOAD_MB} Mo)'}), 413

def draw_result(frame_bgr, result):
    """Dessine sur la frame de référence, comme le pipeline la calcule.

    Les landmarks sont exprimés dans l'image redimensionnée (contract.py,
    règle 1) : dessiner sur l'originale décalerait les cadres.
    """
    pp = CFG.get('preprocessing', {})
    reference = preprocess(
        frame_bgr,
        use_clahe=False,
        width=pp.get('width', 640),
        denoise=pp.get('denoise', 'gaussian'),
        clahe_clip=pp.get('clahe_clip', 2.0),
        clahe_grid=pp.get('clahe_grid', 8),
    )
    return draw(reference.copy(), result, CFG)


def _num(value):
    """Convertit les types NumPy en float JSON (None si absent ou non fini)."""
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, max_mb=MAX_UPLOAD_MB)

def _frame_to_base64(frame_bgr):
    """Encode BGR frame as base64 JPEG."""
    ok, buf = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return None
    return base64.b64encode(buf).decode('ascii')


def _find_ffmpeg():
    """ffmpeg du système, sinon celui fourni par le paquet imageio-ffmpeg."""
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def _encode_video_base64(raw_path):
    """Convertit le MP4 (mp4v) en H.264, seul format lu par les navigateurs.

    Retourne (base64, None) ou (None, message d'avertissement).
    """
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        return None, 'ffmpeg introuvable : pip install imageio-ffmpeg'

    fd, h264_path = tempfile.mkstemp(suffix='.mp4')
    os.close(fd)
    try:
        subprocess.run([
            ffmpeg, '-y', '-i', raw_path,
            # largeur max 1280 et dimensions paires (exigé par yuv420p)
            '-vf', "scale='trunc(min(1280,iw)/2)*2':-2",
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
            h264_path
        ], check=True, capture_output=True, timeout=180)
        with open(h264_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('ascii'), None
    except subprocess.CalledProcessError as exc:
        app.logger.error('ffmpeg : %s', exc.stderr.decode(errors='replace')[-2000:])
        return None, 'échec de la conversion H.264 (voir le terminal)'
    except subprocess.TimeoutExpired:
        return None, 'conversion H.264 trop longue'
    finally:
        os.unlink(h264_path)

def _result_to_dict(result: FrameResult, mode: str, image_b64: str):
    return {
        'state': result.state,
        'mode': mode,
        'image_base64': image_b64,
        'metrics': {
            'ear': _num(result.ear),
            'mar': _num(result.mar),
            'yaw': _num(result.yaw),
            'pitch': _num(result.pitch),
            'closed_duration_s': _num(result.closed_duration_s),
            'perclos': _num(result.perclos),
            'cnn_prob': _num(result.cnn_prob),
        }
    }

@app.route('/process_image', methods=['POST'])
def process_image():
    file = request.files.get('file')
    mode = request.form.get('mode', 'ear')
    if not file:
        return jsonify({'error': 'Aucun fichier'}), 400

    # Read image
    data = file.read()
    np_arr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({'error': 'Image invalide'}), 400

    if mode not in MODES:
        return jsonify({'error': 'Mode inconnu'}), 400

    pipe = make_pipeline(mode)
    try:
        result = pipe.process(frame, 0.0, instant=True)
        annotated = draw_result(frame, result)
    finally:
        close_pipeline(pipe)
    img_b64 = _frame_to_base64(annotated)

    return jsonify(_result_to_dict(result, mode, img_b64))

@app.route('/process_video', methods=['POST'])
def process_video():
    file = request.files.get('file')
    mode = request.form.get('mode', 'ear')
    return_annotated = request.form.get('return_annotated', 'false').lower() == 'true'
    if not file:
        return jsonify({'error': 'Aucun fichier'}), 400

    if mode not in MODES:
        return jsonify({'error': 'Mode inconnu'}), 400

    suffix = Path(file.filename or '').suffix or '.mp4'
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)

    cap = pipe = None
    somnolence_count = distraction_count = processed = 0
    total_frames = 0
    previous_state = None
    start_time = time.time()
    
    # Per-frame results for charts
    frame_results = []
    # Les images annotées sont écrites au fur et à mesure (pas gardées en RAM)
    writer = raw_path = None
    video_warning = None
    
    # Event tracking
    somnolence_frames = 0
    distraction_frames = 0
    face_found_frames = 0
    eyes_closed_frames = 0
    total_closed_duration = 0.0

    try:
        file.save(tmp_path)
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return jsonify({'error': 'Vidéo illisible (format ou codec non pris en charge)'}), 400

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 1 <= fps <= 120:
            fps = 30.0
        total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        pipe = make_pipeline(mode)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_s = processed / fps
            result = pipe.process(frame, t_s)
            
            # Track metrics
            if result.face_found:
                face_found_frames += 1
            if result.state == 'SOMNOLENCE_SUSPECTEE':
                somnolence_frames += 1
            elif result.state == 'DISTRACTION_SUSPECTEE':
                distraction_frames += 1
            if result.eyes_closed:
                eyes_closed_frames += 1
            if result.closed_duration_s and result.closed_duration_s > 0:
                total_closed_duration = max(total_closed_duration, result.closed_duration_s)
            
            # New alert = state change
            if result.state != previous_state:
                if result.state == 'SOMNOLENCE_SUSPECTEE':
                    somnolence_count += 1
                elif result.state == 'DISTRACTION_SUSPECTEE':
                    distraction_count += 1
            previous_state = result.state
            
            # Store per-frame result
            frame_results.append({
                't': t_s,
                'state': result.state,
                'ear': _num(result.ear),
                'mar': _num(result.mar),
                'yaw': _num(result.yaw),
                'pitch': _num(result.pitch),
                'cnn_prob': _num(result.cnn_prob),
                # bool() : un booléen NumPy fait échouer jsonify
                'eyes_closed': bool(result.eyes_closed),
                'yawning': bool(result.yawning),
                'perclos': _num(result.perclos),
                'closed_duration_s': _num(result.closed_duration_s),
            })
            
            if return_annotated and processed < int(fps * MAX_ANNOTATED_S):
                annotated = draw_result(frame, result)
                if writer is None:
                    fd, raw_path = tempfile.mkstemp(suffix='.mp4')
                    os.close(fd)
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                if writer.isOpened():
                    writer.write(annotated)
                else:
                    video_warning = "OpenCV n'arrive pas à écrire la vidéo annotée"
            
            processed += 1
    finally:
        if cap is not None:
            cap.release()
        if pipe is not None:
            close_pipeline(pipe)
        if writer is not None:
            writer.release()
        os.unlink(tmp_path)
        # en cas d'erreur en cours de route, ne pas laisser le fichier annoté
        if raw_path and sys.exc_info()[0] is not None:
            os.unlink(raw_path)

    if processed == 0:
        return jsonify({'error': 'Aucune image lue dans la vidéo'}), 400

    elapsed = time.time() - start_time
    
    # Calculate summary metrics
    perclos = (eyes_closed_frames / face_found_frames) if face_found_frames > 0 else 0.0
    somnolence_rate = somnolence_frames / processed if processed > 0 else 0.0
    distraction_rate = distraction_frames / processed if processed > 0 else 0.0
    face_detection_rate = face_found_frames / processed if processed > 0 else 0.0
    
    # Encode annotated video if requested
    video_b64 = None
    if raw_path:
        try:
            if video_warning is None:
                video_b64, video_warning = _encode_video_base64(raw_path)
        finally:
            os.unlink(raw_path)

    return jsonify({
        'frames_processed': processed,
        'total_frames': total_frames,
        'avg_fps': processed / elapsed if elapsed > 0 else 0,
        'somnolence_alerts': somnolence_count,
        'distraction_alerts': distraction_count,
        'somnolence_rate': somnolence_rate,
        'distraction_rate': distraction_rate,
        'face_detection_rate': face_detection_rate,
        'perclos': perclos,
        'total_closed_duration_s': float(total_closed_duration),
        'frame_results': frame_results,
        'annotated_video': video_b64,
        'video_warning': video_warning,
        'video_fps': fps,
    })

if __name__ == '__main__':
    print("Starting demo server on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)