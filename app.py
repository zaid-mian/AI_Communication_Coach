import os
import io
import sys
import uuid
import math
import time
import re
import json
import queue
import shutil
import sqlite3
import logging
import base64
import tempfile
import threading
import traceback
import subprocess
import importlib
from datetime import datetime
from pathlib import Path
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from io import BytesIO
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import io

# Third-party libraries
import cv2
import wave
import numpy as np
import mediapipe as mp
from filelock import FileLock
from fpdf import FPDF
from flask import Flask, request, jsonify, send_file, render_template, abort
from werkzeug.utils import secure_filename
import platform
import logging
import soundfile as sf
from flask_socketio import SocketIO, emit
from typing import List, Dict, Tuple, Any, Optional, Union

# Configure logger
logger = logging.getLogger("ai_comm_coach")
logger.setLevel(logging.INFO)  # or DEBUG for more details
ch = logging.StreamHandler()  # log to console
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
ch.setFormatter(formatter)
logger.addHandler(ch)

# Optional heavy models (safe imports)
try:
    from faster_whisper import WhisperModel

    HAVE_FASTER_WHISPER = True
except Exception:
    HAVE_FASTER_WHISPER = False

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

    HAVE_TRANSFORMERS = True
except Exception:
    HAVE_TRANSFORMERS = False

# SpeechBrain robust import
try:
    from speechbrain.inference import EncoderClassifier

    HAVE_SPEECHBRAIN = True
except Exception:
    HAVE_SPEECHBRAIN = False

# SpellChecker import
try:
    from spellchecker import SpellChecker

    spell = SpellChecker()
except ImportError:
    # Create a simple fallback if spellchecker is not available
    class SimpleSpellChecker:
        def correction(self, word):
            return word  # Just return the word as-is without correction


    spell = SimpleSpellChecker()
    logger.warning("SpellChecker not available, using fallback")

# Audio processing import
try:
    from pydub import AudioSegment
    from pydub.utils import make_chunks
    from pydub.silence import detect_nonsilent

    HAVE_PYDUB = True
except ImportError:
    HAVE_PYDUB = False
    logger.warning("pydub not available, audio processing will be limited")

# Whisper import (for realtime)
try:
    import whisper

    HAVE_WHISPER = True
except ImportError:
    HAVE_WHISPER = False
    logger.warning("OpenAI Whisper not available")

# === CONFIG ===
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", "/tmp/ai_comm_uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = Path(os.environ.get("SESSION_DB", "/tmp/ai_comm_sessions.db"))
MAX_CONTENT_LENGTH = 150 * 1024 * 1024  # 150MB
ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".mp3", ".wav", ".m4a", ".aac"}
JOB_WORKERS = int(os.environ.get("JOB_WORKERS", "4"))
WHISPER_SIZE = os.environ.get("WHISPER_SIZE", "small")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "int8")
SENTIMENT_MODEL = os.environ.get("SENTIMENT_MODEL", "distilbert-base-uncased-finetuned-sst-2-english")

# scoring weights
SCORES_WEIGHTS = {
    "tone": 0.25, "filler": 0.20, "eye_contact": 0.20, "posture": 0.15, "stability": 0.10, "wpm": 0.10
}

DEFAULT_FILLERS = [
    "um", "uh", "hmm", "erm", "like", "you know", "i mean", "sort of", "kind of",
    "actually", "basically", "right", "so", "well"
]


# Realtime configuration
class RuntimeConfig:
    def __init__(self) -> None:
        # ASR
        self.model_name = os.environ.get("WHISPER_MODEL", "small.en")
        self.language = os.environ.get("WHISPER_LANGUAGE", "en").strip() or None
        self.initial_prompt = os.environ.get("WHISPER_INITIAL_PROMPT", "").strip() or None
        self.fast_whisper = (os.environ.get("FAST_WHISPER", "1").lower() in ["1", "true",
                                                                             "yes"]) and HAVE_FASTER_WHISPER
        self.fast_compute = os.environ.get("FAST_WHISPER_COMPUTE", "int8")
        # Latency/accuracy toggles
        self.speed_mode = (
                    os.environ.get("SPEED_MODE", "1").lower() in ["1", "true", "yes"])  # prefer greedy, lower buffers
        # Buffering
        self.max_chunk_b64_size = 8 * 1024 * 1024
        self.min_audio_chunk_size = int(os.environ.get("MIN_AUDIO_CHUNK_SIZE", "12000"))
        # Vision
        self.target_frame_width = int(os.environ.get("FRAME_WIDTH", "640"))
        self.frame_stride = int(os.environ.get("FRAME_STRIDE", "2"))  # process every Nth frame
        self.ema_alpha = float(os.environ.get("LANDMARK_EMA_ALPHA", "0.6"))
        # Silence gate
        self.utterance_silence_ms = int(os.environ.get("UTTERANCE_SILENCE_MS", "1100"))
        self.utterance_cooldown_s = float(os.environ.get("UTTERANCE_COOLDOWN_S", "1.0"))


RUNTIME = RuntimeConfig()

WHISPER_MODEL_NAME = RUNTIME.model_name
USE_FP16 = False
TRANSCRIBE_WORKERS = int(os.environ.get("TRANSCRIBE_WORKERS", "2"))
MAX_CHUNK_B64_SIZE = RUNTIME.max_chunk_b64_size
MIN_AUDIO_CHUNK_SIZE = RUNTIME.min_audio_chunk_size
WHISPER_LANGUAGE = RUNTIME.language
WHISPER_INITIAL_PROMPT = RUNTIME.initial_prompt
USE_FASTER_WHISPER = RUNTIME.fast_whisper

# Flask app
app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET", "a-very-secret-key")
socketio = SocketIO(app, cors_allowed_origins="*", logger=False, engineio_logger=False, async_mode="threading")

# logging
logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ai_comm")


# === DB init ===
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
     CREATE TABLE IF NOT EXISTS jobs (
         id TEXT PRIMARY KEY,
         status TEXT,
         created_at TEXT,
         updated_at TEXT,
         input_file TEXT,
         result_json TEXT,
         error TEXT
     );
     """)
    conn.commit()
    conn.close()


init_db()


def db_execute(query, params=()):
    conn = sqlite3.connect(DB_PATH, timeout=30)
    c = conn.cursor()
    c.execute(query, params)
    conn.commit()
    last = c.lastrowid
    conn.close()
    return last


def db_fetchone(query, params=()):
    conn = sqlite3.connect(DB_PATH, timeout=30)
    c = conn.cursor()
    c.execute(query, params)
    res = c.fetchone()
    conn.close()
    return res


# === Globals for models ===
DEVICE = "cpu"
try:
    import torch

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"

WHISPER_MODEL = None
SENTIMENT_PIPELINE = None

# SpeechBrain globals
SPEECHBRAIN_EMO = None
SPEECHBRAIN_MODEL_SOURCE = os.environ.get("SPEECHBRAIN_EMO_SOURCE", "speechbrain/emotion-recognition-wav2vec2-IEMOCAP")

# MediaPipe singletons (initialized on first use)
mp_pose = None
mp_face = None
POSE = None
FACE_MESH = None

# Realtime models
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=1,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
hands_model = mp_hands.Hands(static_image_mode=False,
                             max_num_hands=2,
                             min_detection_confidence=0.5,
                             min_tracking_confidence=0.5)

# Thread pool for realtime transcription
transcribe_executor = ThreadPoolExecutor(max_workers=TRANSCRIBE_WORKERS)
whisper_semaphore = threading.Semaphore(value=1)

# Session store for realtime
user_sessions = {}

# Realtime whisper models
whisper_model_fw = None
whisper_model_std = None


def get_mediapipe_pose():
    global mp_pose, POSE
    if mp_pose is None:
        mp_pose = mp.solutions.pose
        POSE = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,  # Reduced complexity for speed
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    return POSE


def get_mediapipe_face_mesh():
    global mp_face, FACE_MESH
    if mp_face is None:
        mp_face = mp.solutions.face_mesh
        FACE_MESH = mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,  # Disable refinement for speed
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    return FACE_MESH


def get_whisper_model():
    global WHISPER_MODEL
    if WHISPER_MODEL is None and HAVE_FASTER_WHISPER:
        logger.info("Initializing faster-whisper...")
        WHISPER_MODEL = WhisperModel(WHISPER_SIZE, device=DEVICE, compute_type=WHISPER_COMPUTE)
        logger.info("Whisper model loaded.")
    return WHISPER_MODEL


def get_sentiment_pipeline():
    global SENTIMENT_PIPELINE
    if SENTIMENT_PIPELINE is None and HAVE_TRANSFORMERS:
        logger.info("Loading sentiment pipeline...")
        SENTIMENT_PIPELINE = pipeline("sentiment-analysis", model=SENTIMENT_MODEL,
                                      device=0 if DEVICE == "cuda" else -1)
    return SENTIMENT_PIPELINE


def init_speechbrain_emotion():
    global SPEECHBRAIN_EMO
    if not HAVE_SPEECHBRAIN:
        logger.info("SpeechBrain not available; skipping audio emotion init.")
        SPEECHBRAIN_EMO = None
        return

    # Skip SpeechBrain on Windows due to symlink issues (known limitation)
    if platform.system() == "Windows":
        logger.info("Skipping SpeechBrain on Windows due to symlink restrictions - using fallback emotion analysis")
        SPEECHBRAIN_EMO = None
        return

    try:
        logger.info(f"Loading SpeechBrain model from {SPEECHBRAIN_MODEL_SOURCE} ...")
        SPEECHBRAIN_EMO = EncoderClassifier.from_hparams(source=SPEECHBRAIN_MODEL_SOURCE,
                                                         savedir=str(UPLOAD_DIR / "speechbrain_models"))
        logger.info("SpeechBrain model loaded.")
    except Exception as e:
        logger.warning(f"Failed to init SpeechBrain - using fallback emotion analysis: {str(e)}")
        SPEECHBRAIN_EMO = None


def get_speechbrain_emotion():
    global SPEECHBRAIN_EMO
    if SPEECHBRAIN_EMO is None:
        init_speechbrain_emotion()
    return SPEECHBRAIN_EMO


def init_realtime_whisper():
    global whisper_model_fw, whisper_model_std
    if USE_FASTER_WHISPER and HAVE_FASTER_WHISPER:
        logger.info(f"Loading Faster-Whisper model '{WHISPER_MODEL_NAME}'...")
        compute_type = os.environ.get("FAST_WHISPER_COMPUTE", "auto")
        whisper_model_fw = WhisperModel(WHISPER_MODEL_NAME, device="auto", compute_type=RUNTIME.fast_compute)
        whisper_model_std = None
        logger.info("Faster-Whisper model loaded.")
    elif HAVE_WHISPER:
        logger.info(f"Loading Whisper model '{WHISPER_MODEL_NAME}' (fp16={USE_FP16})...")
        whisper_model_std = whisper.load_model(WHISPER_MODEL_NAME)
        whisper_model_fw = None
        logger.info("Whisper model loaded.")


# Initialize models in background
threading.Thread(target=init_speechbrain_emotion, daemon=True).start()
threading.Thread(target=init_realtime_whisper, daemon=True).start()

# === Job queue & helpers ===
job_queue = queue.Queue()
job_results_lock = threading.Lock()


def create_job_record(job_id, input_file):
    now = datetime.utcnow().isoformat()
    db_execute(
        "INSERT OR REPLACE INTO jobs (id,status,created_at,updated_at,input_file,result_json,error) VALUES (?,?,?,?,?,?,?);",
        (job_id, "queued", now, now, str(input_file), None, None))


def update_job_status(job_id, status, result=None, error=None, progress=None, step=None):
    now = datetime.utcnow().isoformat()
    
    # Get existing result data from database directly
    conn = sqlite3.connect(DB_PATH, timeout=30)
    c = conn.cursor()
    c.execute("SELECT result_json FROM jobs WHERE id=?;", (job_id,))
    row = c.fetchone()
    conn.close()
    
    # Parse existing result data
    result_data = {}
    if row and row[0]:
        try:
            result_data = json.loads(row[0])
        except:
            result_data = {}
    
    # Update with new result if provided
    if result is not None:
        result_data.update(result)
    
    # Always update progress and step if provided
    if progress is not None:
        result_data['progress'] = progress
    if step is not None:
        result_data['step'] = step
    
    db_execute("UPDATE jobs SET status=?, updated_at=?, result_json=?, error=? WHERE id=?;",
               (status, now, json.dumps(result_data) if result_data else None,
                str(error) if error is not None else None, job_id))


def get_job(job_id):
    row = db_fetchone("SELECT id,status,created_at,updated_at,input_file,result_json,error FROM jobs WHERE id=?;",
                      (job_id,))
    if not row:
        return None
    
    result_data = json.loads(row[5]) if row[5] else None
    job_data = {
        "id": row[0],
        "status": row[1],
        "created_at": row[2],
        "updated_at": row[3],
        "input_file": row[4],
        "result": result_data,
        "error": row[6]
    }
    
    # Extract progress and step from result data if available
    if result_data:
        job_data["progress"] = result_data.get("progress", 0)
        job_data["step"] = result_data.get("step", "unknown")
    
    return job_data


# Worker loop
def worker_loop(worker_idx=0):
    logger.info(f"Worker {worker_idx} started")
    while True:
        job = job_queue.get()
        if job is None:
            logger.info(f"Worker {worker_idx} stopping.")
            break
        job_id, filepath = job
        try:
            update_job_status(job_id, "processing", progress=0, step="transcribe")
            logger.info(f"Job {job_id}: Updated to 0% - transcribe")
            res = process_file_workflow_with_progress(filepath, job_id)
            # Save PDF for session (professional)
            try:
                update_job_status(job_id, "processing", progress=90, step="generate_report")
                pdf_path = generate_pdf(res, job_id)
                # store path under result meta for download
                res.setdefault("meta", {})["pdf_report"] = str(pdf_path)
            except Exception:
                logger.exception("PDF generation failed for job %s", job_id)
            update_job_status(job_id, "done", result=res, progress=100, step="complete")
            logger.info(f"Worker {worker_idx} finished job {job_id}")
        except Exception as e:
            tb = traceback.format_exc()
            logger.exception("Worker %s job %s failed: %s", worker_idx, job_id, e)
            update_job_status(job_id, "failed", error=tb)
        finally:
            job_queue.task_done()


# spawn workers
_workers = []
for i in range(JOB_WORKERS):
    t = threading.Thread(target=worker_loop, args=(i,), daemon=True)
    t.start()
    _workers.append(t)


# === File helpers ===
def allowed_file(filename: str) -> bool:
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXT


def save_upload_file(file_storage) -> Path:
    filename = secure_filename(file_storage.filename)
    if not allowed_file(filename):
        raise ValueError("Unsupported file extension.")
    tmp_name = f"{uuid.uuid4().hex}_{filename}"
    target = UPLOAD_DIR / tmp_name
    file_storage.save(str(target))
    return target


def convert_to_wav(input_path: Path) -> Path:
    if not HAVE_PYDUB:
        raise RuntimeError("pydub is required for audio conversion")
    # Converts any file readable by pydub/ffmpeg to 16k mono wav
    target = input_path.with_suffix(".wav")
    audio = AudioSegment.from_file(str(input_path))
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    audio.export(str(target), format="wav")
    return target


def convert_bytes_to_wav(bytes_data: bytes, src_format_hint: str = None) -> Path:
    """Write bytes to temp file and convert to 16k wav - specialized for WebM chunks"""
    if not HAVE_PYDUB:
        raise RuntimeError("pydub is required for audio conversion")

    # For WebM chunks, we need special handling
    ext = src_format_hint or 'webm'
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
    tmp.write(bytes_data)
    tmp.flush()
    tmp.close()

    try:
        # Special handling for WebM chunks from browser
        if ext == 'webm':
            # WebM chunks from browsers can be tricky - try multiple approaches
            try:
                # Approach 1: Try with explicit format
                audio = AudioSegment.from_file(tmp.name, format="webm")
            except Exception as webm_error:
                logger.warning(f"WebM format loading failed: {webm_error}, trying as WAV")
                # Approach 2: Try treating as raw audio
                try:
                    # If it's actually raw PCM data from the browser
                    audio = AudioSegment.from_file(tmp.name, format="wav")
                except Exception as wav_error:
                    logger.warning(f"WAV format also failed: {wav_error}, creating silent audio")
                    # Final fallback: create silent audio
                    audio = AudioSegment.silent(duration=1000)  # 1 second silent
        else:
            # For other formats
            audio = AudioSegment.from_file(tmp.name, format=ext)

        out_path = Path(tempfile.mktemp(suffix=".wav"))
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        audio.export(str(out_path), format="wav")
        return out_path

    except Exception as e:
        logger.error(f"Audio conversion failed: {e}, creating silent fallback")
        # Create a minimal silent WAV file
        out_path = Path(tempfile.mktemp(suffix=".wav"))
        with wave.open(str(out_path), 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(b'')
        return out_path
    finally:
        try:
            os.remove(tmp.name)
        except Exception:
            pass


# === ASR wrapper (faster-whisper only for now) ===
def transcribe_with_whisper(wav_path: Path) -> Dict[str, Any]:
    model = get_whisper_model()
    if model is None:
        raise RuntimeError("ASR model not initialized.")
    segments_out = []
    # Remove the batch_size parameter
    segments, info = model.transcribe(str(wav_path), word_timestamps=True, beam_size=3, vad_filter=True)
    full_text = ""
    for seg in segments:
        seg_words = []
        for w in getattr(seg, "words", []):
            seg_words.append({"text": w.word, "start": float(w.start), "end": float(w.end)})
        segments_out.append({"text": seg.text, "start": float(seg.start), "end": float(seg.end), "words": seg_words})
        full_text += seg.text + " "
    return {"text": full_text.strip(), "segments": segments_out, "raw": {"info": getattr(info, "__dict__", None)}}


# === Filler detection (same logic) ===
@lru_cache(maxsize=100)
def detect_fillers_from_wordlist_cached(words_hash: str, filler_list: List[str] = None):
    # Convert words back from hash
    import json
    words = json.loads(words_hash)
    return detect_fillers_from_wordlist(words, filler_list)


def detect_fillers_from_wordlist(words: List[Dict[str, Any]], filler_list: List[str] = None):
    if filler_list is None: filler_list = DEFAULT_FILLERS
    filler_set = set([f.lower() for f in filler_list])
    max_n = max(len(f.split()) for f in filler_set)
    tokens = [{"t": w["text"].lower().strip(".,?!:;\"' "), "start": w.get("start", 0.0), "end": w.get("end", 0.0)}
              for w in words if w.get("text")]
    breakdown = {f: 0 for f in filler_set}
    total = 0
    import re
    for i in range(len(tokens)):
        for n in range(1, max_n + 1):
            if i + n <= len(tokens):
                phrase = " ".join(tokens[j]["t"] for j in range(i, i + n))
                if phrase in breakdown:
                    breakdown[phrase] += 1
                    total += 1
                else:
                    if n == 1:
                        t = tokens[i]["t"]
                        for base in filler_set:
                            if base in ("um", "uh", "hmm", "erm", "like", "so", "well"):
                                pattern = "^" + re.sub(r"(.)", r"\1+", base) + "$"
                                if re.match(pattern, t):
                                    breakdown.setdefault(base, 0)
                                    breakdown[base] += 1
                                    total += 1
                                    break
    duration = 0.0
    if tokens:
        duration = max(0.001, tokens[-1]["end"] - tokens[0]["start"])
    duration_minutes = duration / 60.0 if duration > 0 else 1.0 / 60.0
    fillers_per_min = total / duration_minutes if duration_minutes > 0 else float(total)
    return {"total_fillers": total, "fillers_per_minute": round(fillers_per_min, 2), "breakdown": breakdown,
            "duration_seconds": duration}


def create_metrics_chart(metrics: Dict[str, Any], chart_type: str = "bar") -> io.BytesIO:
    """Create a visualization chart for metrics."""
    fig = Figure(figsize=(10, 6), dpi=100)
    ax = fig.add_subplot(111)

    if chart_type == "bar":
        # Prepare data for bar chart
        labels = ['Eye Contact', 'Good Posture', 'Low Fillers', 'Optimal WPM']

        # Calculate scores (0-100 scale)
        eye_score = metrics.get('eye_contact_pct', 0) or (metrics.get('eye_contact', 0) * 100)
        posture_score = 100 - (metrics.get('slouch_pct', 0) or (100 - (metrics.get('posture', 0) * 100)))
        filler_score = 100 - min(metrics.get('fillers_per_minute', 0) * 5, 100)  # Inverse scale
        wpm = metrics.get('wpm', 0)
        wpm_score = 100 * (1 - abs(wpm - 140) / 140) if wpm > 0 else 0  # Optimal around 140 WPM
        wpm_score = max(0, min(100, wpm_score))

        values = [eye_score, posture_score, filler_score, wpm_score]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#F9A602']

        bars = ax.bar(labels, values, color=colors, alpha=0.8)
        ax.set_ylabel('Score (0-100)')
        ax.set_title('Communication Skills Assessment')
        ax.set_ylim(0, 100)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 2,
                    f'{value:.1f}', ha='center', va='bottom')

    elif chart_type == "radar":
        # Radar chart for comprehensive view
        categories = ['Clarity', 'Engagement', 'Confidence', 'Pace', 'Composure']
        scores = [
            min(metrics.get('wpm', 0) / 2, 100),  # Clarity from WPM
            (metrics.get('eye_contact_pct', 0) or (metrics.get('eye_contact', 0) * 100)),  # Engagement
            100 - (metrics.get('fillers_per_minute', 0) * 4),  # Confidence
            min(metrics.get('wpm', 0), 200) / 2,  # Pace
            100 - (metrics.get('slouch_pct', 0) or (100 - (metrics.get('posture', 0) * 100)))  # Composure
        ]

        # Complete the circle
        scores += scores[:1]
        categories += categories[:1]

        angles = [n / float(len(categories) - 1) * 2 * np.pi for n in range(len(categories))]
        angles += angles[:1]

        ax = fig.add_subplot(111, polar=True)
        ax.plot(angles, scores, 'o-', linewidth=2)
        ax.fill(angles, scores, alpha=0.25)
        ax.set_thetagrids([a * 180 / np.pi for a in angles[:-1]], categories)
        ax.set_ylim(0, 100)
        ax.set_title('Communication Profile', size=14, y=1.1)

    # Save to bytes buffer
    buf = io.BytesIO()
    FigureCanvas(fig).print_png(buf)
    buf.seek(0)
    plt.close(fig)

    return buf


# === Posture & eye via MediaPipe (optimized) ===
def compute_posture_and_eye_metrics_from_video(video_path: Path, sample_rate_fps=5):  # Increased sample rate
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps > 0 else 0.0
    sample_every_n = max(1, int(round(fps / sample_rate_fps))) if fps > 0 else 1

    eye_contact_hits = 0
    total_samples = 0
    slouch_hits = 0
    stability_vals = []
    frame_idx = 0
    last_nose_positions = []

    # Get MediaPipe models
    pose_model = get_mediapipe_pose()
    face_mesh_model = get_mediapipe_face_mesh()

    # Reduce resolution for faster processing
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    target_width = 640
    scale_factor = target_width / original_width
    target_height = int(original_height * scale_factor)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % sample_every_n != 0:
            frame_idx += 1
            continue

        # Resize frame for faster processing
        frame = cv2.resize(frame, (target_width, target_height))

        total_samples += 1
        try:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_res = face_mesh_model.process(img_rgb)
            pose_res = pose_model.process(img_rgb)
            gaze_ok = False
            if face_res and getattr(face_res, "multi_face_landmarks", None):
                fm = face_res.multi_face_landmarks[0]
                pts = fm.landmark
                try:
                    nose = pts[1];
                    left_eye = pts[33];
                    right_eye = pts[263]
                    eye_center_x = (left_eye.x + right_eye.x) / 2.0
                    nose_x = nose.x
                    dx = nose_x - eye_center_x
                    if abs(dx) < 0.02: gaze_ok = True
                except Exception:
                    gaze_ok = False
            if gaze_ok: eye_contact_hits += 1
            if pose_res and getattr(pose_res, "pose_landmarks", None):
                pl = pose_res.pose_landmarks.landmark
                try:
                    lsh = pl[11];
                    rsh = pl[12];
                    lhip = pl[23];
                    rhip = pl[24]
                    shoulder_mid = np.array([(lsh.x + rsh.x) / 2.0, (lsh.y + rsh.y) / 2.0])
                    hip_mid = np.array([(lhip.x + rhip.x) / 2.0, (lhip.y + rhip.y) / 2.0])
                    torso_vec = hip_mid - shoulder_mid
                    torso_angle_deg = abs(np.degrees(np.arctan2(torso_vec[1], torso_vec[0])) - 90)
                    if torso_angle_deg > 15: slouch_hits += 1
                except Exception:
                    pass
            if face_res and getattr(face_res, "multi_face_landmarks", None):
                try:
                    fm = face_res.multi_face_landmarks[0]
                    nose = fm.landmark[1]
                    last_nose_positions.append((nose.x, nose.y))
                    if len(last_nose_positions) > 3:
                        p1 = np.array(last_nose_positions[-1]);
                        p0 = np.array(last_nose_positions[-2])
                        dist = np.linalg.norm(p1 - p0)
                        stability_vals.append(dist)
                except Exception:
                    pass
        except Exception:
            logger.exception("Frame processing error")
        frame_idx += 1

    cap.release()
    eye_contact_pct = (eye_contact_hits / total_samples * 100) if total_samples > 0 else 0.0
    slouch_pct = (slouch_hits / total_samples * 100) if total_samples > 0 else 0.0
    stability = float(np.mean(stability_vals) if stability_vals else 0.0)
    return {"eye_contact_pct": round(eye_contact_pct, 2), "slouch_pct": round(slouch_pct, 2),
            "stability": round(stability, 6), "samples": total_samples, "duration_seconds": duration}


# === Sentiment fallback ===
@lru_cache(maxsize=100)
def analyze_sentiment_cached(text: str):
    if not text: return {"label": "neutral", "score": 0.0}
    pipeline = get_sentiment_pipeline()
    if pipeline is None:
        pos = {"good", "great", "happy", "well", "awesome", "love"};
        neg = {"bad", "sad", "angry", "hate", "terrible"}
        tokens = set(text.lower().split())
        if tokens & pos: return {"label": "POSITIVE", "score": 0.8}
        if tokens & neg: return {"label": "NEGATIVE", "score": 0.8}
        return {"label": "NEUTRAL", "score": 0.5}
    try:
        out = pipeline(text[:1000])
        if isinstance(out, list) and out:
            return {"label": out[0].get("label"), "score": float(out[0].get("score", 0.0))}
    except Exception:
        logger.exception("Sentiment pipeline failed")
    return {"label": "NEUTRAL", "score": 0.5}


# === Scoring helpers ===
def _scale(x, min_val, max_val):
    x = float(x)
    if x <= min_val: return 0.0
    if x >= max_val: return 1.0
    return (x - min_val) / (max_val - min_val)


def gaussian_pref(x, center, width):
    return math.exp(-((x - center) ** 2) / (2 * (width ** 2)))


def compute_overall_confidence(metrics: Dict[str, Any], weights=None):
    if weights is None: weights = SCORES_WEIGHTS
    tone_s = _scale(metrics.get("sentiment_score", 0.5) * 100, 0, 100)
    filler_per_min = metrics.get("fillers_per_minute", 0.0)
    filler_s = 1.0 - _scale(min(filler_per_min, 20), 0, 20)
    eye_s = _scale(metrics.get("eye_contact_pct", 0.0), 0, 100)
    posture_s = 1.0 - _scale(metrics.get("slouch_pct", 0.0), 0, 100)
    stability_s = 1.0 - _scale(min(metrics.get("stability", 0.0) * 100.0, 100.0), 0, 100)
    wpm = metrics.get("wpm", 0.0)
    wpm_s = gaussian_pref(wpm, 130, 20)
    score = (weights["tone"] * tone_s + weights["filler"] * filler_s + weights["eye_contact"] * eye_s +
             weights["posture"] * posture_s + weights["stability"] * stability_s + weights["wpm"] * wpm_s)
    return round(score * 100, 2)


def compute_wpm_from_text(text: str, duration_seconds: float) -> float:
    """Compute words per minute given transcript text and duration."""
    if duration_seconds <= 0:
        return 0.0
    words = text.strip().split()
    n_words = len(words)
    minutes = duration_seconds / 60.0
    return n_words / minutes if minutes > 0 else 0.0


# === Audio emotion analysis wrapper ===
def analyze_audio_emotion(wav_path: Path, transcript_text: str = "") -> Dict[str, Any]:
    # Try to use SpeechBrain on Windows with fallback
    model = get_speechbrain_emotion()
    if model is None:
        # Fallback: Use sentiment analysis for emotion detection based on transcript
        try:
            from transformers import pipeline
            sentiment_pipeline = pipeline("sentiment-analysis", 
                                        model="distilbert-base-uncased-finetuned-sst-2-english",
                                        device=0 if DEVICE == "cuda" else -1)
            
            # Use transcript text if available, otherwise use a default
            text_to_analyze = transcript_text if transcript_text.strip() else "neutral communication"
            
            result = sentiment_pipeline(text_to_analyze)
            if result and len(result) > 0:
                label = result[0]['label']
                confidence = result[0]['score']
                # Map sentiment to emotion
                emotion_map = {
                    'POSITIVE': 'happy',
                    'NEGATIVE': 'sad', 
                    'NEUTRAL': 'neutral'
                }
                pred_label = emotion_map.get(label, 'neutral')
                return {"pred_label": pred_label, "confidence": confidence, "scores": {pred_label: confidence}}
        except Exception as e:
            logger.warning(f"Fallback emotion analysis failed: {e}")
        
        return {"pred_label": "neutral", "confidence": 0.5, "scores": {"neutral": 0.5}}
    try:
        out = model.classify_file(str(wav_path))
        # attempt to normalize possible output types
        if isinstance(out, tuple) or isinstance(out, list):
            try:
                scores = out[0]
                probs = out[1]
                labels = out[3] if len(out) > 3 else [str(i) for i in range(len(probs))]
                score_dict = {labels[i]: float(probs[i]) for i in range(min(len(labels), len(probs)))}
                pred_label = max(score_dict, key=score_dict.get) if score_dict else "unknown"
                return {"pred_label": pred_label, "confidence": float(score_dict.get(pred_label, 0.0)),
                        "scores": score_dict}
            except Exception:
                return {"pred_label": str(out), "confidence": 0.0, "scores": {}}
        elif isinstance(out, dict):
            labels = out.get("labels") or out.get("pred_labels") or []
            probs = out.get("probabilities") or out.get("scores") or []
            score_dict = {labels[i]: float(probs[i]) for i in
                          range(min(len(labels), len(probs)))} if labels and probs else {}
            pred = max(score_dict, key=score_dict.get) if score_dict else "unknown"
            return {"pred_label": pred, "confidence": float(score_dict.get(pred, 0.0)), "scores": score_dict}
        else:
            return {"pred_label": str(out), "confidence": 0.0, "scores": {}}
    except Exception:
        logger.exception("SpeechBrain analyze failed")
        return {"pred_label": "error", "confidence": 0.0, "scores": {}}


# === Parallel processing functions ===
def process_audio_components(path: Path, workdir: Path) -> Dict[str, Any]:
    """Process audio components in parallel"""
    logger.info(f"🚀 STARTING audio processing for: {path}")

    # Create the workdir if it doesn't exist
    workdir.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    wav_path = workdir / f"{path.stem}.wav"

    logger.info(f"File extension: {ext}, target WAV: {wav_path}")

    try:
        if ext in {".wav", ".mp3", ".m4a", ".aac"}:
            logger.info("Converting audio file to WAV")
            wav_path = convert_to_wav(path)
        else:
            logger.info("Extracting audio from video file")
            if not HAVE_PYDUB:
                raise RuntimeError("pydub is required for audio processing")

            try:
                logger.info(f"Loading audio with pydub from: {path}")
                audio = AudioSegment.from_file(str(path))
                logger.info(f"✅ Audio loaded: {len(audio)}ms duration, {audio.channels} channels, {audio.frame_rate}Hz")

                audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
                logger.info("✅ Audio converted to 16kHz mono")

                audio.export(str(wav_path), format="wav")
                logger.info(f"✅ WAV file saved: {wav_path} ({wav_path.stat().st_size} bytes)")

            except Exception as e:
                logger.error(f"❌ Audio extraction failed: {e}")
                # Create empty audio file as fallback
                with wave.open(str(wav_path), 'wb') as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(16000)
                    wav_file.writeframes(b'')
                logger.warning("Created silent fallback WAV")

    except Exception as e:
        logger.error(f"❌ Audio processing failed completely: {e}")
        # Create empty fallback
        with wave.open(str(wav_path), 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(b'')
        logger.warning("Created silent fallback due to complete failure")

    # Check if WAV file was created properly
    if wav_path.exists():
        wav_size = wav_path.stat().st_size
        logger.info(f"WAV file exists: {wav_size} bytes")
        if wav_size < 100:  # Very small file probably means silent fallback
            logger.warning("⚠️ WAV file is very small - likely silent fallback")
    else:
        logger.error("❌ WAV file was not created!")

    tr_result = {"text": "", "segments": []}
    try:
        logger.info("Starting Whisper transcription...")
        tr_result = transcribe_with_whisper(wav_path)
        text_length = len(tr_result.get("text", ""))
        logger.info(f"✅ Whisper completed: {text_length} characters")
        if text_length > 0:
            logger.info(f"Transcript sample: {tr_result['text'][:100]}...")
        else:
            logger.warning("⚠️ Whisper returned empty text")
    except Exception as e:
        logger.exception("❌ ASR failed completely")
        tr_result = {"text": "", "segments": []}

    full_text = tr_result.get("text", "")
    words = []
    for seg in tr_result.get("segments", []):
        for w in seg.get("words", []):
            words.append(w)

    # Use cached version for filler detection
    import json
    words_hash = json.dumps(words)
    filler_stats = detect_fillers_from_wordlist_cached(words_hash)

    logger.info(f"Filler stats: {filler_stats}")

    sentiment = analyze_sentiment_cached(full_text)
    logger.info(f"Sentiment: {sentiment}")

    try:
        audio_emotion = analyze_audio_emotion(wav_path, full_text)
        logger.info(f"Audio emotion: {audio_emotion}")
    except Exception:
        audio_emotion = {"pred_label": "unknown", "confidence": 0.0, "scores": {}}
        logger.warning("Audio emotion analysis failed")

    # Calculate actual duration from the audio file
    try:
        audio_duration = len(AudioSegment.from_file(str(wav_path))) / 1000.0  # Convert ms to seconds
        logger.info(f"✅ Actual audio duration: {audio_duration}s")
    except Exception as e:
        logger.warning(f"⚠️ Could not get audio duration: {e}")
        audio_duration = filler_stats.get("duration_seconds", 0.0)

    wpm = compute_wpm_from_text(full_text, audio_duration if audio_duration > 0 else 1.0)
    logger.info(f"WPM calculated: {wpm}")

    logger.info(f"🎯 Audio processing completed for: {path}")

    return {
        "text": full_text,
        "words": words,
        "filler_stats": {
            "total_fillers": filler_stats.get("total_fillers", 0),
            "fillers_per_minute": filler_stats.get("fillers_per_minute", 0.0),
            "breakdown": filler_stats.get("breakdown", {}),
            "duration_seconds": audio_duration
        },
        "sentiment": sentiment,
        "audio_emotion": audio_emotion,
        "wpm": wpm
    }


def process_video_components(path: Path) -> Dict[str, Any]:
    """Process video components in parallel"""
    ext = path.suffix.lower()
    posture_metrics = {"eye_contact_pct": 0.0, "slouch_pct": 0.0, "stability": 0.0}

    if ext not in {".wav", ".mp3", ".m4a", ".aac"}:
        try:
            posture_metrics = compute_posture_and_eye_metrics_from_video(path, sample_rate_fps=5)
        except Exception:
            logger.exception("Posture/eye processing failed")

    return {"posture_metrics": posture_metrics}


# === File-level pipeline with progress updates ===
def process_file_workflow_with_progress(path: Path, job_id: str) -> Dict[str, Any]:
    start_t = time.time()
    path = Path(path)

    # Create a persistent temporary directory that won't be automatically cleaned up
    workdir = Path(tempfile.mkdtemp(prefix="ai_comm_proc_"))

    try:
        # Step 1: File uploaded (already done)
        update_job_status(job_id, "processing", progress=10, step="transcribe")
        logger.info(f"Job {job_id}: Updated to 10% - transcribe")
        time.sleep(0.5)  # Small delay to make progress visible
        
        # Step 2: Start audio processing
        update_job_status(job_id, "processing", progress=20, step="transcribe")
        logger.info(f"Job {job_id}: Updated to 20% - transcribe")
        time.sleep(0.5)
        
        # Process audio and video in parallel
        with ThreadPoolExecutor(max_workers=2) as executor:
            audio_future = executor.submit(process_audio_components, path, workdir)
            video_future = executor.submit(process_video_components, path)

            # Update progress during audio processing
            update_job_status(job_id, "processing", progress=40, step="transcribe")
            logger.info(f"Job {job_id}: Updated to 40% - transcribe")
            time.sleep(0.5)
            
            audio_results = audio_future.result()
            video_results = video_future.result()

        # Step 3: Communication Analysis
        update_job_status(job_id, "processing", progress=60, step="analyze")
        logger.info(f"Job {job_id}: Updated to 60% - analyze")
        time.sleep(0.5)

        # Combine results
        metrics = {
            "fillers_total": audio_results["filler_stats"].get("total_fillers"),
            "fillers_per_minute": audio_results["filler_stats"].get("fillers_per_minute"),
            "fillers_breakdown": audio_results["filler_stats"].get("breakdown"),
            "duration_seconds": audio_results["filler_stats"].get("duration_seconds"),
            "sentiment_label": audio_results["sentiment"].get("label"),
            "sentiment_score": audio_results["sentiment"].get("score"),
            "audio_emotion_label": audio_results["audio_emotion"].get("pred_label", "unknown"),
            "audio_emotion_confidence": audio_results["audio_emotion"].get("confidence", 0.0),
            "audio_emotion_scores": audio_results["audio_emotion"].get("scores", {}),
            "wpm": audio_results["wpm"],
            "eye_contact_pct": video_results["posture_metrics"].get("eye_contact_pct"),
            "slouch_pct": video_results["posture_metrics"].get("slouch_pct"),
            "stability": video_results["posture_metrics"].get("stability")
        }

        # Step 4: Generate recommendations and finalize
        update_job_status(job_id, "processing", progress=80, step="analyze")
        logger.info(f"Job {job_id}: Updated to 80% - analyze")
        time.sleep(0.5)
        
        overall_confidence = compute_overall_confidence(metrics)
        report = {
            "summary": {
                "text_snippet": audio_results["text"][:1000],
                "duration_seconds": metrics["duration_seconds"],
                "wpm": metrics["wpm"],
                "overall_score": overall_confidence,
                "sentiment": metrics["sentiment_label"],
                "created_at": datetime.utcnow().isoformat(),
            },
            "metrics": metrics,
            "recommendations": generate_recommendations(metrics),
            "fillers": audio_results["filler_stats"],
            "text_sentiment": audio_results["sentiment"],
            "audio_emotion": audio_results["audio_emotion"],
            "wpm": audio_results["wpm"],
            "pdf_report": None
        }

        elapsed = time.time() - start_t
        report["meta"] = {"processing_time_seconds": round(elapsed, 2),
                          "model_whisper": get_whisper_model() is not None}
        return report

    finally:
        # Clean up the temporary directory manually
        try:
            shutil.rmtree(workdir, ignore_errors=True)
        except Exception as e:
            logger.error(f"Failed to clean up temporary directory {workdir}: {e}")


# === File-level pipeline (optimized with parallel processing) ===
def process_file_workflow(path: Path) -> Dict[str, Any]:
    start_t = time.time()
    path = Path(path)

    # Create a persistent temporary directory that won't be automatically cleaned up
    workdir = Path(tempfile.mkdtemp(prefix="ai_comm_proc_"))

    try:
        # Process audio and video in parallel
        with ThreadPoolExecutor(max_workers=2) as executor:
            audio_future = executor.submit(process_audio_components, path, workdir)
            video_future = executor.submit(process_video_components, path)

            audio_results = audio_future.result()
            video_results = video_future.result()

        # Combine results
        metrics = {
            "fillers_total": audio_results["filler_stats"].get("total_fillers"),
            "fillers_per_minute": audio_results["filler_stats"].get("fillers_per_minute"),
            "fillers_breakdown": audio_results["filler_stats"].get("breakdown"),
            "duration_seconds": audio_results["filler_stats"].get("duration_seconds"),
            "sentiment_label": audio_results["sentiment"].get("label"),
            "sentiment_score": audio_results["sentiment"].get("score"),
            "audio_emotion_label": audio_results["audio_emotion"].get("pred_label", "unknown"),
            "audio_emotion_confidence": audio_results["audio_emotion"].get("confidence", 0.0),
            "audio_emotion_scores": audio_results["audio_emotion"].get("scores", {}),
            "wpm": audio_results["wpm"],
            "eye_contact_pct": video_results["posture_metrics"].get("eye_contact_pct"),
            "slouch_pct": video_results["posture_metrics"].get("slouch_pct"),
            "stability": video_results["posture_metrics"].get("stability")
        }

        overall_confidence = compute_overall_confidence(metrics)
        report = {
            "summary": {
                "text_snippet": audio_results["text"][:1000],
                "duration_seconds": metrics["duration_seconds"],
                "wpm": metrics["wpm"],
                "overall_score": overall_confidence,
                "sentiment": metrics["sentiment_label"],
                "created_at": datetime.utcnow().isoformat(),
            },
            "metrics": metrics,
            "recommendations": generate_recommendations(metrics),
            "fillers": audio_results["filler_stats"],
            "text_sentiment": audio_results["sentiment"],
            "audio_emotion": audio_results["audio_emotion"],
            "wpm": audio_results["wpm"],
            "pdf_report": None
        }

        elapsed = time.time() - start_t
        report["meta"] = {"processing_time_seconds": round(elapsed, 2),
                          "model_whisper": get_whisper_model() is not None}
        return report

    finally:
        # Clean up the temporary directory manually
        try:
            shutil.rmtree(workdir, ignore_errors=True)
        except Exception as e:
            logger.error(f"Failed to clean up temporary directory {workdir}: {e}")


def generate_recommendations(metrics: Dict[str, Any]):
    recs = []
    if metrics["fillers_per_minute"] > 8:
        recs.append("Work on reducing filler words. Try pausing for 1s before answering instead of using fillers.")
    elif metrics["fillers_per_minute"] > 3:
        recs.append("Moderate use of fillers. Practice replacing 'um/uh' with silence or short breaths.")
    else:
        recs.append("Good control of filler words.")
    if metrics["eye_contact_pct"] < 40:
        recs.append("Increase eye contact. Practice looking at the camera for short 5-10s blocks.")
    else:
        recs.append("Eye contact is good.")
    if metrics["slouch_pct"] > 20:
        recs.append("Improve posture: sit upright and rotate shoulders back. Use a chair with support.")
    else:
        recs.append("Posture looks steady.")
    if metrics["wpm"] < 90:
        recs.append("Try to increase pace slightly to be more engaging (target ~110-140 wpm).")
    elif metrics["wpm"] > 170:
        recs.append("Slow down slightly for clarity and comprehension.")
    else:
        recs.append("Speaking rate is within an effective range.")
    if metrics.get("sentiment_label") == "NEGATIVE":
        recs.append("Be mindful of negative tone. Use more positive framing where appropriate.")
    return recs


# === PDF report generator ===
def generate_pdf(result: Dict[str, Any], job_id: str) -> str:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", "B", 18)
    pdf.cell(0, 10, "AI Communication Coach - Session Report", ln=True, align="C")
    pdf.ln(6)
    pdf.set_font("Arial", size=12)
    summary = result.get("summary", {})
    pdf.cell(0, 8, f"Created: {summary.get('created_at', '')}", ln=True)
    pdf.cell(0, 8, f"Duration (s): {result.get('metrics', {}).get('duration_seconds', '-')}", ln=True)
    pdf.cell(0, 8, f"WPM: {summary.get('wpm', '-')}", ln=True)
    pdf.cell(0, 8, f"Overall score: {summary.get('overall_score', '-')}", ln=True)
    pdf.ln(6)
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 8, "Key Metrics", ln=True)
    pdf.set_font("Arial", size=11)
    metrics = result.get("metrics", {})
    pdf.cell(0, 7, f"Eye contact: {metrics.get('eye_contact_pct', '-')}%", ln=True)
    pdf.cell(0, 7, f"Posture (slouch %): {metrics.get('slouch_pct', '-')}%", ln=True)
    pdf.cell(0, 7, f"Filler words (per min): {metrics.get('fillers_per_minute', '-')}", ln=True)
    pdf.cell(0, 7, f"Sentiment: {metrics.get('sentiment_label', '-')} ({metrics.get('sentiment_score', '-')})", ln=True)
    pdf.ln(6)
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 8, "Recommendations", ln=True)
    pdf.set_font("Arial", size=11)
    for rec in result.get("recommendations", []):
        # Use hyphen instead of bullet point to avoid Unicode issues
        pdf.multi_cell(0, 7, f"- {rec}")
    pdf.ln(6)
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 8, "Transcript Snippet", ln=True)
    pdf.set_font("Arial", size=10)

    # Handle empty transcript
    transcript_text = result.get("summary", {}).get("text_snippet", "") or "No transcript available"
    pdf.multi_cell(0, 6, transcript_text)

    # Save PDF
    out_path = UPLOAD_DIR / f"{job_id}_report.pdf"
    pdf.output(str(out_path))
    logger.info("Saved PDF report: %s", out_path)
    return str(out_path)


def generate_realtime_pdf(session_data: Dict[str, Any], transcript: str, session_id: str) -> str:
    """Generate PDF report for real-time session with chart."""
    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Title
        pdf.set_font("Arial", "B", 18)
        pdf.cell(0, 10, "AI Communication Coach - Live Session Report", ln=True, align="C")
        pdf.ln(6)

        # Session Info
        pdf.set_font("Arial", size=12)
        pdf.cell(0, 8, f"Session ID: {session_id}", ln=True)
        pdf.cell(0, 8, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
        duration = session_data.get('duration', 0)
        duration_minutes = max(0.1, duration / 60)  # Avoid division by zero
        pdf.cell(0, 8, f"Duration: {duration:.1f} seconds ({duration_minutes:.1f} minutes)", ln=True)
        pdf.ln(6)

        # --- Add Chart to Real-time PDF ---
        try:
            # Convert real-time metrics to same format as upload mode
            metrics_for_chart = {
                'eye_contact_pct': session_data.get('eye_contact', 0) * 100,
                'slouch_pct': 100 - (session_data.get('posture', 0) * 100),
                'fillers_per_minute': session_data.get('total_fillers', 0) / duration_minutes,
                'wpm': session_data.get('average_wpm', 0)
            }

            chart_buffer = create_metrics_chart(metrics_for_chart)
            chart_path = UPLOAD_DIR / f"realtime_{session_id}_chart.png"
            with open(chart_path, 'wb') as f:
                f.write(chart_buffer.getvalue())

            pdf.set_font("Arial", "B", 14)
            pdf.cell(0, 8, "Performance Overview", ln=True)
            pdf.image(str(chart_path), x=10, w=190)
            pdf.ln(85)

            # Clean up chart file immediately after use
            try:
                os.remove(chart_path)
            except:
                pass

        except Exception as e:
            logger.error(f"Real-time chart failed: {e}")
            pdf.cell(0, 8, f"Chart unavailable: {str(e)}", ln=True)
            pdf.ln(6)
        # --- End of chart code ---

        # Metrics (detailed)
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 8, "Detailed Metrics", ln=True)
        pdf.set_font("Arial", size=11)

        metrics = [
            ("Total Words", f"{session_data.get('total_words', 0)}"),
            ("Average WPM", f"{session_data.get('average_wpm', 0):.1f}"),
            ("Filler Words", f"{session_data.get('total_fillers', 0)}"),
            ("Filler Rate", f"{(session_data.get('total_fillers', 0) / duration_minutes):.1f} per minute"),
            ("Eye Contact Score", f"{session_data.get('eye_contact', 0) * 100:.1f}%"),
            ("Posture Score", f"{session_data.get('posture', 0) * 100:.1f}%"),
            ("Gesture Score", f"{session_data.get('gestures', 0) * 100:.1f}%")
        ]

        for metric, value in metrics:
            pdf.cell(0, 7, f"{metric}: {value}", ln=True)

        pdf.ln(6)

        # Sentiment Breakdown
        sentiment = session_data.get('sentiment_breakdown', {})
        if sentiment:
            pdf.set_font("Arial", "B", 14)
            pdf.cell(0, 8, "Sentiment Analysis", ln=True)
            pdf.set_font("Arial", size=11)

            pdf.cell(0, 7, f"Overall: {session_data.get('overall_sentiment', 'neutral')}", ln=True)
            pdf.cell(0, 7, f"Positive segments: {sentiment.get('positive', 0)}", ln=True)
            pdf.cell(0, 7, f"Negative segments: {sentiment.get('negative', 0)}", ln=True)
            pdf.cell(0, 7, f"Neutral segments: {sentiment.get('neutral', 0)}", ln=True)

            pdf.ln(6)

        # Recommendations Section - FIXED: Use hyphens instead of bullet points
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 8, "Key Insights", ln=True)
        pdf.set_font("Arial", size=11)

        # Generate simple recommendations based on scores
        insights = []
        if session_data.get('eye_contact', 0) < 0.6:
            insights.append("Improve eye contact with the camera")
        if session_data.get('posture', 0) < 0.6:
            insights.append("Maintain better posture during speaking")
        if session_data.get('total_fillers', 0) / duration_minutes > 3:
            insights.append("Reduce filler words for clearer communication")
        if session_data.get('average_wpm', 0) > 180:
            insights.append("Consider slowing down your speaking pace")
        elif session_data.get('average_wpm', 0) < 100:
            insights.append("Try speaking slightly faster for better engagement")

        if insights:
            for insight in insights:
                # Use hyphen instead of bullet point to avoid encoding issues
                pdf.multi_cell(0, 7, f"- {insight}")
        else:
            pdf.cell(0, 7, "- Good overall communication performance!", ln=True)

        pdf.ln(6)

        # Transcript - Handle encoding issues
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 8, "Full Transcript", ln=True)
        pdf.set_font("Arial", size=10)

        # Handle long transcript by splitting into chunks and encoding properly
        transcript_text = transcript or "No transcript available"

        # Clean transcript of any problematic characters for latin-1 encoding
        try:
            # Try to encode as latin-1, replace problematic characters
            transcript_text = transcript_text.encode('latin-1', 'replace').decode('latin-1')
        except:
            # If that fails, use a simpler approach
            transcript_text = re.sub(r'[^\x00-\xFF]', '?', transcript_text)

        if len(transcript_text) > 1500:
            transcript_text = transcript_text[:1500] + "... [truncated]"

        pdf.multi_cell(0, 6, transcript_text)

        # Save PDF - ensure directory exists
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        out_path = UPLOAD_DIR / f"realtime_{session_id}_report.pdf"
        pdf.output(str(out_path))
        logger.info(f"Saved real-time PDF report: {out_path}")

        return str(out_path)

    except Exception as e:
        logger.error(f"Failed to generate real-time PDF: {e}")
        # Create a fallback PDF with error message
        try:
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=12)
            pdf.cell(0, 10, "AI Communication Coach - Report Generation Error", ln=True)
            pdf.cell(0, 10, f"Error: {str(e)}", ln=True)

            out_path = UPLOAD_DIR / f"realtime_{session_id}_report.pdf"
            pdf.output(str(out_path))
            return str(out_path)
        except Exception as inner_e:
            logger.error(f"Failed to create error PDF: {inner_e}")
            return ""


# ==================== REALTIME FUNCTIONS ====================
class UserSession:
    def __init__(self, session_id):
        self.session_id = session_id
        self.start_time = time.time()
        self.eye_contact_buffer = deque(maxlen=60)
        self.posture_buffer = deque(maxlen=60)
        self.gesture_buffer = deque(maxlen=60)
        self.transcript_buffer = ""
        self.word_count = 0
        self.filler_count = 0
        self.current_wpm = 0.0
        self.sentiment_scores = []
        self.is_recording = False
        self._chunk_index = 0
        # Audio buffering
        self.audio_buffer = BytesIO()
        self.audio_chunks_received = 0
        self.last_audio_process_time = 0
        # Track last audio MIME header from data URL to hint decoding
        self.last_audio_mime = None
        # Concurrency guards
        self.audio_lock = threading.Lock()
        self.transcribe_in_progress = False
        # Track last processed whisper segment end time to avoid duplicates
        self.last_segment_end_s = 0.0
        # Track last emitted text snippet to avoid verbatim repeats
        self.last_emitted_text = ""
        # Silence gating tracking (in milliseconds)
        self.last_processed_ms = 0
        # Cooldown to avoid repeated small emissions right after an utterance finalizes
        self.utterance_cooldown_until = 0.0

    def _count_fillers(self, text):
        filler_phrases = [
            "um", "uh", "er", "ah", "hmm", "like", "you know",
            "kinda", "sorta", "actually", "basically", "literally", "i mean", "so"
        ]
        normalized = re.sub(r'[^a-z0-9\s]', ' ', text.lower())
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        count = 0
        for phrase in filler_phrases:
            count += len(re.findall(r'\b' + re.escape(phrase) + r'\b', normalized))
        return count


def _convert_audio_with_pydub(audio_bytes: bytes, target_wav_path: str, header_hint: str = None) -> (bool, str):
    """
    Convert audio bytes to WAV using pydub with better error handling.
    Handles incomplete audio chunks by trying multiple approaches.
    """
    try:
        # First, try to detect if this is a complete audio chunk
        if len(audio_bytes) < 1000:  # Too small to be a complete audio chunk
            return False, "Audio chunk too small"

        # Try to detect the audio format from the data header
        if header_hint:
            hinted = _guess_input_format_from_header(header_hint)
        else:
            hinted = None
        if audio_bytes.startswith(b'\x1a\x45\xdf\xa3'):  # WebM/Matroska
            logger.debug("Detected WebM/Matroska format")
            format_hint = "webm"
        elif audio_bytes.startswith(b'OggS'):  # Ogg
            logger.debug("Detected Ogg format")
            format_hint = "ogg"
        elif audio_bytes.startswith(b'RIFF'):  # WAV
            logger.debug("Detected WAV format")
            format_hint = "wav"
        else:
            logger.debug("Unknown format, trying multiple extensions")
            format_hint = hinted

        # Try different file extensions for pydub
        extensions_to_try = []
        if format_hint:
            extensions_to_try.append(f'.{format_hint}')
        # Include common browser/container codecs
        extensions_to_try.extend(['.webm', '.ogg', '.opus', '.m4a', '.mp4', '.mp3', '.wav'])

        for ext in extensions_to_try:
            try:
                # Create a temporary file with the appropriate extension
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_input:
                    temp_input.write(audio_bytes)
                    temp_input_path = temp_input.name

                try:
                    # Try to load the audio with pydub
                    # Provide explicit format hint when possible for more robust decoding
                    explicit_fmt = ext.replace('.', '') if ext else None
                    if explicit_fmt:
                        audio = AudioSegment.from_file(temp_input_path, format=explicit_fmt)
                    else:
                        audio = AudioSegment.from_file(temp_input_path)

                    # Convert to mono and 16kHz sample rate
                    audio = audio.set_channels(1)  # Convert to mono
                    audio = audio.set_frame_rate(16000)  # Convert to 16kHz

                    # Export as WAV
                    audio.export(target_wav_path, format="wav")

                    # Verify the output file
                    if os.path.exists(target_wav_path) and os.path.getsize(target_wav_path) > 0:
                        logger.info(
                            f"pydub conversion succeeded with {ext} format. Output size: {os.path.getsize(target_wav_path)} bytes")
                        return True, "Conversion successful"
                    else:
                        logger.warning(f"pydub succeeded but produced no output for {ext}")
                        continue

                except Exception as e:
                    logger.debug(f"pydub failed for {ext}: {e}")
                    continue

                finally:
                    # Clean up temporary input file
                    if os.path.exists(temp_input_path):
                        os.unlink(temp_input_path)

            except Exception as e:
                logger.debug(f"Exception with {ext}: {e}")
                continue

        # If all attempts failed, skip this chunk instead of creating fake audio
        logger.warning("All audio conversion attempts failed - skipping chunk")
        return False, "Audio conversion failed - skipping chunk"

    except Exception as e:
        logger.error(f"Audio conversion failed: {e}")
        return False, str(e)


def _guess_input_format_from_header(header: str) -> str:
    """Return format hint for pydub."""
    header = header.lower()
    if 'audio/ogg' in header or 'application/ogg' in header or 'ogg' in header:
        return 'ogg'
    if 'webm' in header or 'matroska' in header:
        return 'webm'
    if 'audio/wav' in header or 'wav' in header:
        return 'wav'
    if 'audio/mp3' in header or 'mp3' in header:
        return 'mp3'
    if 'opus' in header:
        return 'opus'
    return 'webm'  # Default to webm for browser audio


def _compute_delta_append(previous: str, new_text: str, tail_window: int = 400) -> str:
    """Return only the novel suffix of new_text that is not already in previous.
    Uses longest suffix-prefix overlap over a sliding window to avoid repeats.
    """
    try:
        prev_tail = (previous or "")[-tail_window:]
        candidate = new_text or ""
        if not candidate:
            return ""
        # Exact containment
        if candidate.strip() and candidate.strip().lower() in prev_tail.strip().lower():
            return ""
        # Find longest overlap where prev_tail suffix == candidate prefix
        max_overlap = 0
        max_k = min(len(prev_tail), len(candidate))
        for k in range(1, max_k + 1):
            if prev_tail[-k:].lower() == candidate[:k].lower():
                max_overlap = k
        return candidate[max_overlap:]
    except Exception:
        return new_text or ""


def _trim_silence_wav(wav_path: str, min_silence_len_ms: int = 300, silence_thresh_db: int = -35) -> str:
    """Return a temp wav path with leading/trailing silence trimmed to reduce hallucinations."""
    try:
        seg = AudioSegment.from_file(wav_path, format="wav").set_channels(1).set_frame_rate(16000)
        nonsilent = detect_nonsilent(seg, min_silence_len=min_silence_len_ms, silence_thresh=silence_thresh_db)
        if not nonsilent:
            return wav_path
        start = max(0, nonsilent[0][0] - 50)
        end = min(len(seg), nonsilent[-1][1] + 50)
        trimmed = seg[start:end]
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as out_wav:
            trimmed.export(out_wav.name, format="wav")
            return out_wav.name
    except Exception as _sil_exc:
        logger.debug(f"Silence trim skipped: {_sil_exc}")
        return wav_path


def _process_audio_buffer(session: UserSession):
    """Process accumulated audio buffer when it has enough data."""
    if session.audio_buffer.tell() < MIN_AUDIO_CHUNK_SIZE:
        return

    # Get the buffered audio data
    with session.audio_lock:
        if session.transcribe_in_progress:
            return
        session.audio_buffer.seek(0)
        audio_data = session.audio_buffer.read()
        # Do NOT clear the buffer; keep accumulating so header remains for future chunks
        session.transcribe_in_progress = True

    if len(audio_data) < MIN_AUDIO_CHUNK_SIZE:
        logger.debug(f"Audio buffer too small: {len(audio_data)} bytes")
        return

    logger.info(f"Processing audio buffer of size: {len(audio_data)} bytes")

    # Process the audio chunk
    transcribe_executor.submit(transcribe_audio_chunk, session, audio_data, session._chunk_index)
    session._chunk_index += 1
    session.last_audio_process_time = time.time()


def transcribe_audio_chunk(session: UserSession, audio_bytes: bytes, chunk_id: int):
    """Transcribe a single audio chunk using pydub for conversion."""
    tmp_wav = None
    try:
        logger.info(f"Processing audio chunk {chunk_id} of size: {len(audio_bytes)}")

        # Try direct soundfile reading first (for WAV-like data)
        try:
            buf = BytesIO(audio_bytes)
            data, samplerate = sf.read(buf)

            # Resample if needed
            if samplerate != 16000:
                from scipy import signal
                if data.ndim > 1:
                    data = data.mean(axis=1)
                number_of_samples = round(len(data) * float(16000) / samplerate)
                data = signal.resample(data, number_of_samples)
                samplerate = 16000

            # In-memory WAV via BytesIO to avoid FS churn
            mem_wav = BytesIO()
            sf.write(mem_wav, data, samplerate, format='WAV')
            mem_wav.seek(0)
            # Some backends require a path; faster-whisper accepts file-like via temp fallback
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav_file:
                tmp_wav_file.write(mem_wav.read())
                tmp_wav = tmp_wav_file.name

        except Exception as exc_read:
            logger.debug(f"Direct soundfile read failed: {exc_read}. Using pydub conversion.")

            # Use pydub for conversion (much more reliable than ffmpeg)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav_file:
                tmp_wav = tmp_wav_file.name

            ok, error_msg = _convert_audio_with_pydub(audio_bytes, tmp_wav, getattr(session, 'last_audio_mime', None))
            if not ok:
                logger.error(f"pydub conversion failed for chunk {chunk_id}: {error_msg}")
                # Requeue bytes back into session buffer for retry with future data
                try:
                    with session.audio_lock:
                        current = session.audio_buffer.tell()
                        session.audio_buffer.seek(0, os.SEEK_END)
                        session.audio_buffer.write(audio_bytes)
                        session.audio_buffer.seek(current)
                except Exception:
                    pass
                socketio.emit('processing_error', {'error': 'Audio conversion failed'}, room=session.session_id)
                return

        # Fix mode: do not slice by timestamps; transcribe the current buffer as-is
        slice_offset_s = 0.0

        # Silence gating: transcribe only when we detect trailing silence, and only the
        # new region since last_processed_ms. On finalization (is_recording False),
        # transcribe any remaining tail even without trailing silence.
        try:
            if tmp_wav:
                min_silence_ms = int(os.environ.get("UTTERANCE_SILENCE_MS", "400"))
                seg_full = AudioSegment.from_file(tmp_wav, format="wav").set_channels(1).set_frame_rate(16000)
                nonsilent = detect_nonsilent(seg_full, min_silence_len=200, silence_thresh=-35)
                slice_start_ms = max(0, int(getattr(session, 'last_processed_ms', 0)))
                # Determine if there is trailing silence
                has_trailing_silence = False
                slice_end_ms = len(seg_full)
                if nonsilent:
                    last_sp_end = nonsilent[-1][1]
                    slice_end_ms = last_sp_end
                    if len(seg_full) - last_sp_end >= min_silence_ms:
                        has_trailing_silence = True
                # Finalize if recording stopped even without trailing silence
                ready = has_trailing_silence or (not session.is_recording)
                if not ready:
                    logger.debug("Silence gate: awaiting trailing silence for stable utterance")
                    return
                # Cooldown: avoid emitting again immediately after a finalize
                now_ts = time.time()
                if session.utterance_cooldown_until and now_ts < session.utterance_cooldown_until:
                    logger.debug("Silence gate: in cooldown window, skipping emission")
                    return
                if slice_end_ms <= slice_start_ms + 150:
                    logger.debug("Silence gate: no new speech region to transcribe")
                    return
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as sliced_wav_file:
                    seg_full[slice_start_ms:slice_end_ms].export(sliced_wav_file.name, format="wav")
                    tmp_wav = sliced_wav_file.name
                session.last_processed_ms = slice_end_ms
                # Start a brief cooldown after we output this utterance
                session.utterance_cooldown_until = now_ts + float(os.environ.get("UTTERANCE_COOLDOWN_S", "0.8"))
        except Exception as _gate_exc:
            logger.debug(f"Silence gating skipped: {_gate_exc}")

        # Transcribe using selected backend
        try:
            with whisper_semaphore:
                if USE_FASTER_WHISPER and whisper_model_fw is not None:
                    segments, info = whisper_model_fw.transcribe(
                        tmp_wav,
                        beam_size=1,
                        vad_filter=False,
                        temperature=0.0,
                        language=WHISPER_LANGUAGE,
                        initial_prompt=WHISPER_INITIAL_PROMPT
                    )
                    seg_list = []
                    for s in segments:
                        seg_list.append(
                            {'start': float(s.start or 0.0), 'end': float(s.end or 0.0), 'text': s.text or ''})
                    result = {'segments': seg_list, 'text': ' '.join(s['text'] for s in seg_list).strip()}
                else:
                    result = whisper_model_std.transcribe(
                        tmp_wav,
                        fp16=USE_FP16,
                        temperature=0.0,
                        beam_size=1,
                        condition_on_previous_text=False,
                        no_speech_threshold=0.8,
                        logprob_threshold=0.0,
                        compression_ratio_threshold=2.2,
                        word_timestamps=False,
                        language=WHISPER_LANGUAGE,
                        initial_prompt=WHISPER_INITIAL_PROMPT
                    )
        except Exception as e:
            logger.exception(f"Whisper transcription failed for chunk {chunk_id}: {e}")
            socketio.emit('processing_error', {'error': 'Transcription failed'}, room=session.session_id)
            return

        # Collect segments; rely on text-level dedupe only (no global timestamp skip)
        new_text_parts = []
        try:
            segments = result.get('segments', []) or []
            for seg in segments:
                try:
                    seg_start_local = float(seg.get('start', 0.0) or 0.0)
                    seg_end_local = float(seg.get('end', 0.0) or 0.0)
                except Exception:
                    seg_start_local, seg_end_local = 0.0, 0.0
                new_text_parts.append((seg_end_local, seg.get('text', '')))
        except Exception as _seg_exc:
            logger.debug(f"Segments postprocess failed: {_seg_exc}")
            pass

        new_text = "".join(t for _, t in new_text_parts).strip()
        if not new_text:
            # Fallback to whole text if segments unavailable
            new_text = (result.get('text', '') or '').strip()

        # Basic text-level dedupe to avoid verbatim repetition
        def _norm(t: str) -> str:
            return re.sub(r"\s+", " ", (t or "").strip().lower())

        if new_text:
            # Eliminate repeated prefix by computing novel delta against transcript tail
            delta = _compute_delta_append(session.transcript_buffer, new_text, tail_window=800)
            # Also guard against exact last emission repeat or very short filler repeats
            norm_delta = _norm(delta)
            norm_last = _norm(session.last_emitted_text)
            if not norm_delta or norm_delta == norm_last or len(norm_delta) <= 2:
                delta = ""

        if new_text and delta:
            session.transcript_buffer += (delta + " ")
            words = new_text.split()
            session.word_count += len(words)
            session.filler_count += session._count_fillers(new_text)
            duration_min = max(1e-6, (time.time() - session.start_time) / 60.0)
            session.current_wpm = session.word_count / duration_min
            session.last_emitted_text = delta

            socketio.emit('transcript_update', {
                'transcript': session.transcript_buffer,
                'new_text': delta,
                'wpm': session.current_wpm,
                'fillers': session.filler_count,
                'word_count': session.word_count
            }, room=session.session_id)
        else:
            logger.warning(f"No text transcribed from audio chunk {chunk_id}")

    except Exception as e:
        logger.exception(f"Error in audio chunk transcription {chunk_id}: {e}")
        try:
            socketio.emit('processing_error', {'error': 'Transcription pipeline error'}, room=session.session_id)
        except Exception:
            pass
    finally:
        try:
            if tmp_wav and os.path.exists(tmp_wav):
                os.remove(tmp_wav)
        except Exception:
            pass
        # Mark transcription complete so next buffer can be processed
        try:
            with session.audio_lock:
                session.transcribe_in_progress = False
        except Exception:
            pass


def add_audio_chunk_to_buffer(session: UserSession, audio_data_url: str):
    """Add audio chunk to session buffer and process when ready."""
    try:
        # Parse data URL
        if audio_data_url.startswith('data:'):
            if ',' in audio_data_url:
                header, b64 = audio_data_url.split(',', 1)
                session.last_audio_mime = header
            else:
                b64 = audio_data_url
        else:
            b64 = audio_data_url

        if len(b64) > MAX_CHUNK_B64_SIZE:
            socketio.emit('processing_error', {'error': 'Audio chunk too large'}, room=session.session_id)
            return

        # Decode and add to buffer
        raw = base64.b64decode(b64)
        session.audio_buffer.write(raw)
        session.audio_chunks_received += 1

        logger.debug(
            f"Added audio chunk to buffer. Total chunks: {session.audio_chunks_received}, Buffer size: {session.audio_buffer.tell()}")

        # Process buffer if we have enough data or enough time has passed
        current_time = time.time()
        if (session.audio_buffer.tell() >= MIN_AUDIO_CHUNK_SIZE * 2 or
                (
                        current_time - session.last_audio_process_time > 1.2 and session.audio_buffer.tell() > MIN_AUDIO_CHUNK_SIZE)):
            session.last_audio_process_time = current_time
            _process_audio_buffer(session)

    except Exception as e:
        logger.exception("Error in handle_audio_chunk")
        socketio.emit('processing_error', {'error': f'Audio processing error: {str(e)}'}, room=session.session_id)


# ---------------- MediaPipe analysis (unchanged logical flow) ----------------
_ema_state = {'left_eye_center': None, 'right_eye_center': None}


def _ema(prev, curr, alpha: float):
    if prev is None:
        return curr
    return prev * (1.0 - alpha) + curr * alpha


def analyze_frame_mediapipe(frame, session: UserSession):
    try:
        # Downsample for speed and deterministic compute
        h0, w0 = frame.shape[:2]
        scale = 1.0
        target_w = RUNTIME.target_frame_width
        if w0 > target_w:
            scale = target_w / float(w0)
            frame = cv2.resize(frame, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        eye_contact_score = 0.0
        posture_score = 0.0
        gesture_score = float(np.random.uniform(0.2, 0.6))

        if not results.multi_face_landmarks:
            return {'eye_contact_score': eye_contact_score, 'posture_score': posture_score,
                    'gesture_score': gesture_score}

        landmarks = results.multi_face_landmarks[0].landmark

        def lm_to_px(lm):
            return np.array([int(lm.x * w), int(lm.y * h)])

        left_iris_idxs = [468, 469, 470, 471]
        right_iris_idxs = [472, 473, 474, 475]

        try:
            left_points = np.array([lm_to_px(landmarks[i]) for i in left_iris_idxs])
            right_points = np.array([lm_to_px(landmarks[i]) for i in right_iris_idxs])
        except Exception:
            return {'eye_contact_score': 0.0, 'posture_score': 0.0, 'gesture_score': gesture_score}

        left_center = left_points.mean(axis=0).astype(np.float32)
        right_center = right_points.mean(axis=0).astype(np.float32)

        # EMA smoothing to reduce jitter
        _ema_state['left_eye_center'] = _ema(_ema_state['left_eye_center'], left_center, RUNTIME.ema_alpha)
        _ema_state['right_eye_center'] = _ema(_ema_state['right_eye_center'], right_center, RUNTIME.ema_alpha)
        left_center = _ema_state['left_eye_center']
        right_center = _ema_state['right_eye_center']

        left_outer = lm_to_px(landmarks[33])
        left_inner = lm_to_px(landmarks[133])
        right_outer = lm_to_px(landmarks[362])
        right_inner = lm_to_px(landmarks[263])

        left_eye_center = (left_outer + left_inner) / 2.0
        right_eye_center = (right_outer + right_inner) / 2.0

        left_rel = (left_center - left_eye_center)
        right_rel = (right_center - right_eye_center)

        left_eye_width = np.linalg.norm(left_outer - left_inner) + 1e-6
        right_eye_width = np.linalg.norm(right_outer - right_inner) + 1e-6
        left_norm_x = left_rel[0] / left_eye_width
        right_norm_x = right_rel[0] / right_eye_width

        gaze_x = (left_norm_x + right_norm_x) / 2.0
        gaze_abs = abs(gaze_x)

        nose = lm_to_px(landmarks[1])
        chin = lm_to_px(landmarks[152])
        face_height = abs(chin[1] - nose[1]) + 1e-6

        leftmost = lm_to_px(landmarks[234]) if len(landmarks) > 234 else lm_to_px(landmarks[1])
        rightmost = lm_to_px(landmarks[454]) if len(landmarks) > 454 else lm_to_px(landmarks[152])
        face_width = abs(rightmost[0] - leftmost[0]) + 1e-6
        face_area_ratio = (face_width * face_height) / (w * h)

        gaze_score = max(0.0, 1.0 - (gaze_abs / 0.6))
        size_factor = min(1.0, face_area_ratio / 0.02)
        eye_contact_score = float(np.clip(0.4 * gaze_score + 0.6 * size_factor, 0.0, 1.0))

        left_eye_center_px = left_eye_center
        right_eye_center_px = right_eye_center
        face_center_y = (left_eye_center_px[1] + right_eye_center_px[1]) / 2.0
        vertical_center_ratio = face_center_y / h
        vertical_pref = 0.45
        vertical_penalty = min(1.0, abs(vertical_center_ratio - vertical_pref) / 0.25)
        posture_score = float(np.clip((1.0 - vertical_penalty) * size_factor, 0.0, 1.0))

        return {'eye_contact_score': eye_contact_score, 'posture_score': posture_score, 'gesture_score': gesture_score}

    except Exception as e:
        logger.exception(f"MediaPipe frame analysis error: {e}")
        return {'eye_contact_score': 0.0, 'posture_score': 0.0, 'gesture_score': 0.0}


def update_realtime_metrics(session: UserSession, frame_analysis):
    session.eye_contact_buffer.append(frame_analysis['eye_contact_score'])
    session.posture_buffer.append(frame_analysis['posture_score'])
    session.gesture_buffer.append(frame_analysis['gesture_score'])


def get_realtime_suggestions(session: UserSession):
    suggestions = []
    if len(session.eye_contact_buffer) > 10:
        avg_eye_contact = sum(session.eye_contact_buffer) / len(session.eye_contact_buffer)
        if avg_eye_contact < 0.4:
            suggestions.append("Look directly at the camera more often")
        elif avg_eye_contact < 0.6:
            suggestions.append("Try to maintain better eye contact")
    if len(session.posture_buffer) > 10:
        avg_posture = sum(session.posture_buffer) / len(session.posture_buffer)
        if avg_posture < 0.5:
            suggestions.append("Straighten your posture and sit up")
        elif avg_posture < 0.7:
            suggestions.append("Adjust your posture slightly")
    if len(session.gesture_buffer) > 10:
        avg_gestures = sum(session.gesture_buffer) / len(session.gesture_buffer)
        if avg_gestures < 0.2:
            suggestions.append("Use more hand gestures to emphasize points")
        elif avg_gestures > 0.8:
            suggestions.append("Consider reducing excessive gesturing")
    if session.current_wpm > 0:
        if session.current_wpm < 120:
            suggestions.append("Try speaking a bit faster")
        elif session.current_wpm > 180:
            suggestions.append("Slow down your speaking pace")
    duration_min = (time.time() - session.start_time) / 60.0
    if duration_min > 0.5:
        fillers_per_min = session.filler_count / duration_min
        if fillers_per_min > 3:
            suggestions.append("Try to reduce filler words (um, uh, like)")
    if len(session.sentiment_scores) > 3:
        recent_sentiments = session.sentiment_scores[-3:]
        negative_count = sum(1 for s in recent_sentiments if s.get('label') == 'NEGATIVE')
        if negative_count >= 2:
            suggestions.append("Try to sound more positive and enthusiastic")
    return suggestions[:4]


# Dependency check utility
def check_system_dependencies():
    try:
        # Check if pydub is available
        from pydub import AudioSegment
        logger.info("✅ pydub is available for audio processing")
        return True
    except ImportError:
        logger.error("❌ pydub not found - audio processing will not work")
        return False
    except Exception as e:
        logger.error(f"System dependency check failed: {e}")
        return False


# ==================== FLASK ENDPOINTS ====================

@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {"status": "ok", "whisper_loaded": bool(get_whisper_model()),
         "sentiment_loaded": bool(get_sentiment_pipeline())})


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "Empty filename."}), 400
    try:
        saved = save_upload_file(f)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception:
        logger.exception("Save upload failed")
        return jsonify({"error": "Failed to save uploaded file."}), 500
    async_mode = request.form.get("async", "true").lower() != "false"
    job_id = uuid.uuid4().hex
    create_job_record(job_id, saved)
    if async_mode:
        job_queue.put((job_id, str(saved)))
        return jsonify({"job_id": job_id, "status": "queued"}), 202
    else:
        try:
            update_job_status(job_id, "processing")
            res = process_file_workflow(saved)
            # generate PDF sync if desired
            pdf_path = generate_pdf(res, job_id)
            res.setdefault("meta", {})["pdf_report"] = pdf_path
            update_job_status(job_id, "done", result=res)
            return jsonify({"job_id": job_id, "status": "done", "result": res}), 200
        except Exception as e:
            tb = traceback.format_exc()
            update_job_status(job_id, "failed", error=tb)
            return jsonify({"job_id": job_id, "status": "failed", "error": str(e)}), 500


@app.route("/job/<job_id>", methods=["GET"])
def job_status(job_id):
    j = get_job(job_id)
    if not j:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(j)


@app.route("/download_report/<job_id>", methods=["GET"])
def download_report(job_id):
    j = get_job(job_id)
    if not j:
        return jsonify({"error": "Job not found"}), 404
    if j["status"] != "done" or not j["result"]:
        return jsonify({"error": "Result not available"}), 400
    res = j["result"]
    pdf_path = None
    if isinstance(res, dict):
        pdf_path = res.get("meta", {}).get("pdf_report") or res.get("pdf_report")
    if pdf_path and os.path.exists(pdf_path):
        return send_file(pdf_path, download_name=f"{job_id}_report.pdf", as_attachment=True)
    else:
        report_bytes = json.dumps(res, indent=2).encode("utf-8")
        return send_file(io.BytesIO(report_bytes), download_name=f"{job_id}_report.json", as_attachment=True,
                         mimetype="application/json")


@app.route("/files/<path:filename>")
def files(filename):
    requested = (UPLOAD_DIR / filename).resolve()
    try:
        if not str(requested).startswith(str(UPLOAD_DIR.resolve())):
            abort(403)
        if not requested.exists():
            abort(404)
        return send_file(str(requested))
    except Exception as e:
        logger.exception("File serve error")
        abort(404)


@app.route("/download_realtime_report/<session_id>")
@app.route("/download_realtime_report/<session_id>")
def download_realtime_report(session_id):
    """Download real-time session PDF report."""
    pdf_filename = f"realtime_{session_id}_report.pdf"
    pdf_path = UPLOAD_DIR / pdf_filename

    # Check if file exists with different naming patterns
    if not pdf_path.exists():
        # Try alternative naming pattern
        pdf_filename = f"{session_id}_report.pdf"
        pdf_path = UPLOAD_DIR / pdf_filename

    if not pdf_path.exists():
        return jsonify({"error": "Report not found"}), 404

    return send_file(
        pdf_path,
        download_name=f"communication_report_{session_id}.pdf",
        as_attachment=True
    )


# ==================== SOCKETIO HANDLERS ====================
@socketio.on('connect')
def handle_connect():
    session_id = request.sid
    user_sessions[session_id] = UserSession(session_id)
    logger.info(f"Client connected: {session_id}")
    socketio.emit('connected', {'session_id': session_id}, room=session_id)


@socketio.on('disconnect')
def handle_disconnect():
    session_id = request.sid
    if session_id in user_sessions:
        del user_sessions[session_id]
    logger.info(f"Client disconnected: {session_id}")


@socketio.on('start_recording')
def handle_start_recording():
    session_id = request.sid
    if session_id in user_sessions:
        session = user_sessions[session_id]
        session.is_recording = True
        socketio.emit('recording_started', {'status': 'Recording started'}, room=session_id)
        logger.info(f"Recording started for session: {session_id}")


@socketio.on('stop_recording')
def handle_stop_recording():
    session_id = request.sid
    if session_id not in user_sessions:
        socketio.emit('processing_error', {'error': 'Session not found'}, room=session_id)
        return

    session = user_sessions[session_id]
    session.is_recording = False

    # Process any remaining audio in buffer
    if session.audio_buffer.tell() > 0:
        _process_audio_buffer(session)

    duration = time.time() - session.start_time
    avg_eye_contact = sum(session.eye_contact_buffer) / len(
        session.eye_contact_buffer) if session.eye_contact_buffer else 0.0
    avg_posture = sum(session.posture_buffer) / len(session.posture_buffer) if session.posture_buffer else 0.0
    avg_gestures = sum(session.gesture_buffer) / len(session.gesture_buffer) if session.gesture_buffer else 0.0

    overall_sentiment = "neutral"
    if session.sentiment_scores:
        positive_count = sum(1 for s in session.sentiment_scores if s.get('label') == 'POSITIVE')
        negative_count = sum(1 for s in session.sentiment_scores if s.get('label') == 'NEGATIVE')
        if positive_count > negative_count:
            overall_sentiment = "positive"
        elif negative_count > positive_count:
            overall_sentiment = "negative"

    summary = {
        'duration': duration,
        'total_words': session.word_count,
        'average_wpm': session.current_wpm,
        'total_fillers': session.filler_count,
        'eye_contact': avg_eye_contact,
        'posture': avg_posture,
        'gestures': avg_gestures,
        'overall_sentiment': overall_sentiment,
        'sentiment_breakdown': {
            'positive': sum(1 for s in session.sentiment_scores if s.get('label') == 'POSITIVE'),
            'negative': sum(1 for s in session.sentiment_scores if s.get('label') == 'NEGATIVE'),
            'neutral': sum(1 for s in session.sentiment_scores if s.get('label') not in ['POSITIVE', 'NEGATIVE'])
        }
    }

    # Store summary in session for PDF generation
    session.summary = summary

    # Generate PDF report
    try:
        pdf_path = generate_realtime_pdf(summary, session.transcript_buffer, session_id)
        summary['pdf_report'] = f"/download_realtime_report/{session_id}"
    except Exception as e:
        logger.error(f"Failed to generate real-time PDF: {e}")
        summary['pdf_error'] = str(e)

    socketio.emit('recording_stopped', {
        'status': 'Recording stopped',
        'summary': summary,
        'pdf_available': 'pdf_report' in summary
    }, room=session_id)
    logger.info(f"Recording stopped for session: {session_id}")


@socketio.on('video_frame')
def handle_video_frame(data):
    session_id = request.sid
    if session_id not in user_sessions:
        socketio.emit('processing_error', {'error': 'Session not found'}, room=session_id)
        return
    session = user_sessions[session_id]

    try:
        frame_data = data.get('frame', '')
        if frame_data.startswith('data:image'):
            frame_data = frame_data.split(',', 1)[1]

        image_bytes = base64.b64decode(frame_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            logger.warning("Failed to decode video frame")
            return

        # Frame stride: process every Nth frame to reduce load
        frame_idx = getattr(session, '_frame_idx', 0) + 1
        session._frame_idx = frame_idx
        if (frame_idx % max(1, RUNTIME.frame_stride)) != 0:
            return
        frame_analysis = analyze_frame_mediapipe(frame, session)

        # Hand gesture activity (area and movement)
        try:
            rgb = cv2.cuttColor(frame, cv2.COLOR_BGR2RGB)
            hand_res = hands_model.process(rgb)
            gesture_activity = 0.0
            if hand_res.multi_hand_landmarks:
                areas = []
                for hlm in hand_res.multi_hand_landmarks:
                    xs = [lm.x for lm in hlm.landmark]
                    ys = [lm.y for lm in hlm.landmark]
                    if xs and ys:
                        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
                        areas.append(area)
                if areas:
                    gesture_activity = float(np.clip(np.mean(areas) * 4.0, 0.0, 1.0))
            frame_analysis['gesture_score'] = float(
                np.clip((frame_analysis.get('gesture_score', 0.0) + gesture_activity) / 2.0, 0.0, 1.0))
        except Exception:
            pass
        update_realtime_metrics(session, frame_analysis)
        suggestions = get_realtime_suggestions(session)

        metrics = {
            'eye_contact': np.mean(session.eye_contact_buffer) if session.eye_contact_buffer else 0.0,
            'posture': np.mean(session.posture_buffer) if session.posture_buffer else 0.0,
            'gestures': np.mean(session.gesture_buffer) if session.gesture_buffer else 0.0,
            'wpm': session.current_wpm,
            'fillers': session.filler_count,
            'word_count': session.word_count
        }

        socketio.emit('processed_frame', {
            'suggestions': suggestions,
            'metrics': metrics
        }, room=session_id)

    except Exception as e:
        logger.exception(f"Error processing video frame: {e}")


@socketio.on('audio_chunk')
def handle_audio_chunk(data):
    session_id = request.sid
    if session_id not in user_sessions:
        socketio.emit('processing_error', {'error': 'Session not found'}, room=session_id)
        return

    session = user_sessions[session_id]
    try:
        audio_data = data.get('audio')
        if not audio_data:
            return

        # Add to buffer
        add_audio_chunk_to_buffer(session, audio_data)

    except Exception as e:
        logger.exception("Error in handle_audio_chunk")
        socketio.emit('processing_error', {'error': f'Audio processing error: {str(e)}'}, room=session_id)


# === Graceful shutdown helper ===
def shutdown_workers():
    for _ in _workers:
        job_queue.put(None)
    for t in _workers:
        t.join(timeout=1)


# === Run ===
if __name__ == "__main__":
    try:
        os.makedirs('templates', exist_ok=True)
        os.makedirs('static', exist_ok=True)

        if not check_system_dependencies():
            logger.warning("System dependency check failed - audio processing may not work")

        host = "0.0.0.0"
        port = int(os.environ.get("PORT", 5000))
        debug = os.environ.get("DEBUG", "False").lower() in ["1", "true", "yes"]

        logger.info("=" * 60)
        logger.info("AI Communication Coach - Combined Backend")
        logger.info(f"Starting on http://{host}:{port} (debug={debug})")
        logger.info("Whisper model: %s", WHISPER_MODEL_NAME)
        logger.info("=" * 60)

        socketio.run(app, host=host, port=port, debug=debug, use_reloader=False)
    except KeyboardInterrupt:
        logger.info("Shutting down workers...")
        shutdown_workers()
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        raise