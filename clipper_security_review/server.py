#!/usr/bin/env python3
"""
server.py — FastAPI backend for the video automation pipeline.

Three endpoints consumed by the React frontend (ui/src/lib/pipelineClient.js):

  POST /api/transcriptions          Upload a video file; returns { jobId } immediately.
  GET  /api/transcriptions/{job_id} Poll for job status / completed transcript.
  POST /api/clips/export            Semantic search + ffmpeg clip export; returns { clips }.

Exported clip files are served as static assets at /clips/<transcriptId>/<filename>.

Run:
  uvicorn server:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from clip_search import (
    GROQ_API_KEY,                       # hard-coded in clip_search.py — do NOT read from os.environ
    export_clip,
    find_matching_segments,
    transcribe_video,
    refine_clip_boundaries,             # Phase 11: four-pass boundary refinement (replaces apply_sentence_padding)
    compute_partial_hash,               # Phase 5: content-hash for early cache detection
    _transcript_cache_path,             # Phase 5: resolve cache path for pre-check in POST handler
    compute_and_cache_window_embeddings, # Phase 6: build windows + load/store embeddings
    preload_models,                     # Phase 9: warm up ML models at startup
    GroqAuthError,                      # Phase 10: invalid / missing API key (HTTP 401/403)
    GroqNetworkError,                   # Phase 10: no internet at time of API call
    GroqServiceError,                   # Phase 10: Groq rate-limited or server error
)
from clip_search import build_windows, get_sentence_boundaries

# ---------------------------------------------------------------------------
# Directories
#
# Phase 4: UPLOAD_DIR is removed — video files are never copied.  The backend
# works directly from the original file path provided by the frontend.
#
# IMPORTANT: use an absolute path for CLIPS_DIR.  When running as a bundled
# sidecar on macOS, the process working directory is / (the root of the
# read-only system volume), so any relative Path("clips") call raises
# PermissionError at import time and crashes the sidecar before uvicorn
# starts.  We resolve to ~/.clipper/clips which is always writable.
# ---------------------------------------------------------------------------

def _app_data_dir() -> Path:
    """
    Return a guaranteed-writable directory for Clipper's runtime data.

    In production (PyInstaller sidecar): ~/.clipper
    In dev (plain Python / uvicorn):     project root  (same behaviour as before)
    """
    if getattr(sys, "_MEIPASS", None):
        # Running as a PyInstaller bundle — CWD is unreliable, use home dir.
        base = Path.home() / ".clipper"
    else:
        # Running in dev: keep data next to server.py (project root).
        base = Path(__file__).resolve().parent
    base.mkdir(parents=True, exist_ok=True)
    return base


APP_DATA_DIR = _app_data_dir()
CLIPS_DIR    = APP_DATA_DIR / "clips"
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Settings
#
# Phase 8: user-facing settings are stored in a single JSON file in the
# app data directory (~/.clipper/settings.json in production, project root
# in dev).  The Python backend is the source of truth so it can read the
# active Whisper model and Groq key directly without IPC.
# ---------------------------------------------------------------------------

SETTINGS_PATH = APP_DATA_DIR / "settings.json"

_DEFAULT_SETTINGS: dict[str, Any] = {
    "whisper_model": "small",
    "groq_api_key":  "",
}

_VALID_WHISPER_MODELS = ("tiny", "base", "small", "medium", "large")


def _read_settings() -> dict[str, Any]:
    """Return settings merged over defaults.  Falls back to defaults on any error."""
    try:
        if SETTINGS_PATH.exists():
            on_disk = json.loads(SETTINGS_PATH.read_text())
            return {**_DEFAULT_SETTINGS, **on_disk}
    except Exception:
        pass
    return dict(_DEFAULT_SETTINGS)


def _write_settings(settings: dict[str, Any]) -> None:
    """Persist settings to disk atomically (write-then-rename)."""
    tmp = SETTINGS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(settings, indent=2))
    tmp.replace(SETTINGS_PATH)


def _fmt_bytes(n: int) -> str:
    """Human-readable byte count (e.g. '1.2 GB', '840 MB')."""
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} KB"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.1f} MB"
    return f"{n / 1024 ** 3:.2f} GB"


# ---------------------------------------------------------------------------
# In-memory job store
#
# Each job is a plain dict that the background thread writes to and the
# polling endpoint reads from.  We use a lock because the background thread
# and FastAPI's async worker both access the store concurrently.
# ---------------------------------------------------------------------------

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()

_clip_jobs: dict[str, dict[str, Any]] = {}
_clip_jobs_lock = threading.Lock()


def _update_job(job_id: str, **fields: Any) -> None:
    with _jobs_lock:
        _jobs[job_id].update(fields)


def _update_clip_job(job_id: str, **fields: Any) -> None:
    with _clip_jobs_lock:
        _clip_jobs[job_id].update(fields)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Video Automation Pipeline API")

# Allow the Vite dev server (any origin) to call this API during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve exported clip files at /clips/<transcriptId>/<clip_XX.mp4>
app.mount("/clips", StaticFiles(directory=str(CLIPS_DIR)), name="clips")

# ---------------------------------------------------------------------------
# Background model preload (Phase 9 — startup optimisation)
#
# Start warming up the sentence-transformer and cross-encoder models in a
# daemon thread the moment uvicorn finishes importing this module.  This runs
# concurrently with the PyInstaller bootloader's library linking, the Rust
# TCP-poll loop, and the frontend JS bundle parse — so in practice the models
# are fully loaded (or almost so) before the user ever clicks anything.
#
# Without this, the full model load happened only when the frontend called
# POST /api/warmup, meaning the user sat on the "Getting ready…" screen for
# 20–60 s even after the window appeared.  Now /api/warmup just joins the
# already-running thread, which typically returns in < 1 s.
# ---------------------------------------------------------------------------
_preload_thread = threading.Thread(
    target=preload_models,
    daemon=True,
    name="model-preload",
)
_preload_thread.start()


# ---------------------------------------------------------------------------
# Endpoint 0 — Clear all clip files (called on app launch)
# ---------------------------------------------------------------------------

@app.delete("/api/clips/clear")
async def clear_clips():
    """Delete every file and sub-directory inside CLIPS_DIR.

    Called once by the frontend on every app launch (including after crashes)
    so that orphaned clip files from the previous session are always removed
    before the user can interact with the UI (Spec Section 7.4).
    """
    for item in list(CLIPS_DIR.iterdir()):
        try:
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
        except Exception:
            pass
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Endpoint 0b — Connectivity check (Phase 9)
# ---------------------------------------------------------------------------

@app.get("/api/connectivity")
async def check_connectivity():
    """Lightweight server-side internet connectivity check.

    Tries a sequence of lightweight public endpoints in order, returning
    {"connected": true} as soon as any one of them responds.  Multiple
    candidates are used because on managed / corporate Macs (Jamf, MDM) a
    single provider endpoint — especially Google's — is frequently blocked by
    content filters.  Apple's captive-portal URL is tried first because it is
    essentially never blocked on an Apple device.

    System proxy settings (PAC files, authenticated proxies) are picked up via
    urllib.request.getproxies() so the check works behind corporate proxies
    that Python would otherwise silently bypass.

    Returns {"connected": true} or {"connected": false}.
    """
    import urllib.request

    PROBE_URLS = [
        # Apple's captive-portal probe — macOS uses this itself; almost never
        # blocked by corporate firewalls on a managed Mac.
        "https://captive.apple.com/hotspot-detect.html",
        # Secondary Apple endpoint used by older macOS versions.
        "https://www.apple.com/library/test/success.html",
        # Google's generate_204 — useful on non-corporate networks.
        "https://clients3.google.com/generate_204",
        # Cloudflare as a last resort.
        "https://1.1.1.1",
    ]

    # Build an opener that respects the macOS system proxy configuration
    # (network preferences, PAC scripts, authenticated corporate proxies).
    proxies = urllib.request.getproxies()
    opener  = urllib.request.build_opener(
        urllib.request.ProxyHandler(proxies)
    )

    for url in PROBE_URLS:
        try:
            opener.open(url, timeout=5)
            return {"connected": True}
        except Exception:
            continue

    return {"connected": False}


# ---------------------------------------------------------------------------
# Endpoint 0c — ML model warmup (Phase 9)
# ---------------------------------------------------------------------------

@app.post("/api/warmup")
def warmup():
    """Wait for the background model-preload thread, then confirm readiness.

    The sentence-transformer and cross-encoder models begin loading in a
    background daemon thread (_preload_thread) the instant this module is
    imported — long before the frontend ever calls this endpoint.  Here we
    simply join() that thread so we block until it finishes.  On a typical
    machine the join() returns in < 1 s because the models are already loaded
    by the time the user sees the loading screen.

    Falls back to a direct preload_models() call if the thread has already
    been joined or was never started (should not happen in normal use).

    Because this is a plain `def`, FastAPI runs it in its thread pool so
    joining the preload thread never blocks the event loop.
    """
    try:
        if _preload_thread.is_alive():
            _preload_thread.join()
        else:
            # Thread finished before we got here — models are already loaded.
            # Call preload_models() anyway; it's idempotent (returns immediately
            # if the singletons are already initialised).
            preload_models()
        return {"status": "ready"}
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Clipper could not load its AI models. "
                "Please restart the app and try again."
            ),
        ) from exc


# ---------------------------------------------------------------------------
# Endpoints 1-4 — Settings (Phase 8)
# ---------------------------------------------------------------------------

class SettingsPatch(BaseModel):
    whisper_model: str | None = None
    groq_api_key:  str | None = None


@app.get("/api/settings")
async def get_settings():
    """Return current settings (never exposes the hardcoded key)."""
    return _read_settings()


@app.patch("/api/settings")
async def patch_settings(body: SettingsPatch):
    """Update one or more settings and persist immediately."""
    settings = _read_settings()
    if body.whisper_model is not None:
        if body.whisper_model not in _VALID_WHISPER_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Whisper model must be one of: {', '.join(_VALID_WHISPER_MODELS)}.",
            )
        settings["whisper_model"] = body.whisper_model
    if body.groq_api_key is not None:
        settings["groq_api_key"] = body.groq_api_key
    _write_settings(settings)
    return settings


@app.get("/api/settings/cache-size")
async def get_cache_size():
    """Return the total disk space used by the transcription cache."""
    cache_dir = APP_DATA_DIR / "transcripts"
    if not cache_dir.exists():
        return {"bytes": 0, "label": "Empty"}
    total = sum(f.stat().st_size for f in cache_dir.rglob("*") if f.is_file())
    label = _fmt_bytes(total) if total > 0 else "Empty"
    return {"bytes": total, "label": label}


@app.delete("/api/settings/cache")
async def clear_transcription_cache():
    """Delete every cached transcript and embedding in the transcripts folder."""
    cache_dir = APP_DATA_DIR / "transcripts"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Background transcription worker
# ---------------------------------------------------------------------------

def _transcribe_worker(job_id: str, video_path: Path) -> None:
    """Run Whisper transcription in a background thread and update job state.

    Phase 5: if the job was flagged as a cache_hit by the POST handler, the
    worker skips the Whisper heartbeat and resolves the job as soon as the
    cached JSON is loaded (typically well under one second).
    """
    try:
        # Read the cache_hit flag set by the POST handler
        with _jobs_lock:
            cache_hit = _jobs.get(job_id, {}).get("cache_hit", False)

        # Phase 8: read the active Whisper model from user settings so that
        # changing the model in the Settings panel takes effect immediately
        # on the next transcription without requiring an app restart.
        whisper_model = _read_settings().get("whisper_model", "small")

        if cache_hit:
            # Fast path — no Whisper, no heartbeat.  transcribe_video() will
            # return immediately after loading the cached JSON file.
            _update_job(job_id, progress=50, message="Loading cached transcript…")
            segments = transcribe_video(video_path, whisper_model=whisper_model)
        else:
            # Slow path — run Whisper with a progress heartbeat so the bar
            # keeps moving rather than stalling on a single value.
            _update_job(job_id, progress=10, message="Loading speech recognition model…")

            stop_heartbeat = threading.Event()

            def _heartbeat() -> None:
                p = 20
                while not stop_heartbeat.wait(6.0) and p < 85:
                    p = min(p + 2, 85)
                    with _jobs_lock:
                        if _jobs.get(job_id, {}).get("status") == "running":
                            _jobs[job_id]["progress"] = p

            threading.Thread(target=_heartbeat, daemon=True).start()

            _update_job(job_id, progress=20, message="Running speech-to-text…")
            try:
                segments = transcribe_video(video_path, whisper_model=whisper_model)
            finally:
                stop_heartbeat.set()

        if not segments:
            _update_job(
                job_id,
                status="failed",
                progress=100,
                message="Transcription produced no segments. The video may have no speech.",
            )
            return

        _update_job(job_id, progress=90, message="Preparing transcript…")

        # Phase 6: compute (or load from cache) window embeddings immediately
        # after transcription so that the first clip search is instant.
        # This step is non-fatal — if it fails the search still works, just
        # without the pre-computed cache benefit.
        _update_job(job_id, progress=93, message="Building search index…")
        try:
            video_path_for_emb = Path(
                _jobs.get(job_id, {}).get("video_path", "")
            )
            compute_and_cache_window_embeddings(
                video_path_for_emb, whisper_model, segments
            )
        except Exception as emb_exc:
            print(f"[embeddings] Warning: could not pre-compute embeddings: {emb_exc}")

        full_text = " ".join(seg["text"] for seg in segments)

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Transcript complete. Add a keyword to export clips.",
            transcriptId=job_id,
            language="en",
            text=full_text,
            segments=segments,
            cacheHit=cache_hit,   # Phase 5: lets the frontend know this was instant
        )

    except Exception as exc:  # noqa: BLE001
        _update_job(
            job_id,
            status="failed",
            progress=100,
            message=str(exc) or "Transcription failed.",
        )


# ---------------------------------------------------------------------------
# Endpoint 1 — Register video path and start transcription job
#
# Phase 4: the frontend no longer uploads the file.  It sends the original
# file path (obtained via the native Tauri file dialog) as a JSON body.
# The backend validates the path and transcribes directly from it — no copy
# is ever made and the uploads/ directory no longer exists.
# ---------------------------------------------------------------------------

class TranscriptionRequest(BaseModel):
    filePath: str


@app.post("/api/transcriptions", status_code=202)
async def start_transcription(req: TranscriptionRequest):
    """
    Validate the supplied video path, register a job, and start transcription
    in a background thread.  Returns { jobId } immediately so the frontend
    can start polling.

    The video file is never copied — all processing operates on the original
    file at its original location (Spec Section 5.1).
    """
    video_path = Path(req.filePath)

    if not video_path.exists():
        raise HTTPException(
            status_code=400,
            detail=(
                "The video file could not be found. Please check that the file "
                "hasn't been moved or deleted, then try again."
            ),
        )

    if not video_path.is_file():
        raise HTTPException(
            status_code=400,
            detail="The selected path is not a valid file. Please select a video file.",
        )

    job_id = str(uuid.uuid4())

    # Phase 5: detect cache hit synchronously before spawning the thread.
    # compute_partial_hash reads at most 128 KB so this completes in < 2 ms
    # and never blocks the event loop for a meaningful duration.
    # The cache_hit flag is stored in the job so the worker can skip the
    # Whisper heartbeat and resolve the job as soon as the JSON is loaded.
    # Phase 8: use the active Whisper model so the cache key matches whatever
    # model will actually be used — different models produce different caches.
    try:
        active_model = _read_settings().get("whisper_model", "small")
        cache_path = _transcript_cache_path(video_path, active_model)
        cache_hit = cache_path.exists()
    except Exception:
        # If hash computation fails for any reason, fall back to normal flow.
        active_model = "small"
        cache_hit = False

    initial_message = (
        "Loading cached transcript…" if cache_hit else "Starting transcription…"
    )

    # Register the job before starting the thread so the poll endpoint never
    # returns 404 in the brief window before the thread has a chance to run.
    with _jobs_lock:
        _jobs[job_id] = {
            "status":     "running",
            "progress":   4,
            "message":    initial_message,
            "video_path": str(video_path),
            "cache_hit":  cache_hit,     # Phase 5: worker uses this to skip heartbeat
        }

    thread = threading.Thread(
        target=_transcribe_worker,
        args=(job_id, video_path),
        daemon=True,
    )
    thread.start()

    return {"jobId": job_id}


# ---------------------------------------------------------------------------
# Endpoint 2 — Poll transcription job status
# ---------------------------------------------------------------------------

@app.get("/api/transcriptions/{job_id}")
async def get_transcription(job_id: str):
    """
    Return the current state of a transcription job.

    While running: { status, progress, message }
    On success:    { status: "completed", progress: 100, transcriptId, language, text, segments, message }
    On failure:    { status: "failed", progress: 100, message }
    """
    with _jobs_lock:
        job = dict(_jobs.get(job_id, {}))

    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    return job


# ---------------------------------------------------------------------------
# Endpoint 3 — Semantic search + clip export
# ---------------------------------------------------------------------------

def _fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


class ExportRequest(BaseModel):
    keyword: str
    transcriptId: str
    segments: list[dict]


# ---------------------------------------------------------------------------
# Background clip-export worker
# ---------------------------------------------------------------------------

def _export_worker(job_id: str, keyword: str, transcript_id: str, segments: list) -> None:
    """Run semantic search + ffmpeg export in a background thread, emitting
    stage updates that the polling endpoint exposes to the frontend."""
    try:
        # Retrieve the source video saved during transcription upload.
        with _jobs_lock:
            transcript_job = dict(_jobs.get(transcript_id, {}))

        if not transcript_job:
            _update_clip_job(job_id, status="failed", stage="error",
                             message="Transcript job not found.")
            return

        video_path = Path(transcript_job.get("video_path", ""))
        if not video_path.exists():
            _update_clip_job(
                job_id, status="failed", stage="error",
                message=(
                    "The source video file could not be found. It may have been "
                    "moved or deleted. Please start over and select the file again."
                ),
            )
            return

        # ── Groq API key gate ────────────────────────────────────────────────
        # Clip search requires a Groq API key.  Check before starting any
        # pipeline work so the user gets an instant, actionable error rather
        # than waiting through model inference only to fail at Stage 4.
        #
        # _get_effective_groq_key() reads the user's key from settings.json.
        # If empty (no key entered yet), surface the same groq_auth error that
        # Phase 10 defined for an invalid key — the frontend already shows
        # "Could not connect to the AI service. Please check your Groq API key
        # in Settings." with a direct Open Settings button.
        from clip_search import _get_effective_groq_key as _eff_key_fn
        if not _eff_key_fn():
            _update_clip_job(
                job_id,
                status="failed",
                stage="error",
                clips=[],
                errorType="groq_auth",
                message=(
                    "A Groq API key is required to search for clips. "
                    "Please open Settings and enter your Groq API key."
                ),
            )
            return

        # ── Stage 1: Searching + relevance filtering ─────────────────────────
        # Phase 6: load pre-computed embeddings from cache (or compute them now
        # if the cache was cleared or this is the first run after an upgrade).
        # compute_and_cache_window_embeddings() also builds the windows, so
        # the separate build_windows() call is replaced.
        #
        # find_matching_segments runs all five gates internally:
        # Stage 0: query expansion, Stage 1: cosine threshold,
        # Stage 2: silence check, Stage 3: cross-encoder gate,
        # Stage 4: Groq LLM judgment, Stage 5: dedup + gap enforcement.
        _update_clip_job(job_id, stage="searching", message="Searching transcript…")
        # Phase 8: use the active Whisper model so the embedding cache key
        # matches the transcript cache key for this video.
        active_model = _read_settings().get("whisper_model", "small")
        windows, cached_embeddings = compute_and_cache_window_embeddings(
            video_path, active_model, segments
        )
        if not windows:
            _update_clip_job(job_id, status="completed", stage="done", clips=[],
                             message="No matching moments found.")
            return

        matches = find_matching_segments(
            windows, keyword, top_n=5, threshold=None,
            # groq_api_key is no longer passed — GROQ_API_KEY is used internally
            precomputed_embeddings=cached_embeddings,   # Phase 6: skip re-encoding
        )
        if not matches:
            _update_clip_job(job_id, status="completed", stage="done", clips=[],
                             message="No matching moments found.")
            return

        # ── Stage 2: Cutting (one update per clip) ───────────────────────────
        # Boundary refinement and relevance re-ranking are handled inside
        # find_matching_segments; we now use word-level timestamps directly
        # and apply sentence-boundary-aware padding (0 s by default for server).
        sentence_boundaries = get_sentence_boundaries(segments)
        total = len(matches)
        export_subdir = CLIPS_DIR / transcript_id
        export_subdir.mkdir(parents=True, exist_ok=True)

        # Phase 11.5: total video duration for the position bar (last segment's end time).
        video_duration = segments[-1]["end"] if segments else 0.0

        clips = []
        for i, match in enumerate(matches, start=1):
            _update_clip_job(job_id, stage="cutting", cutting_index=i,
                             cutting_total=total,
                             message=f"Cutting clip {i} of {total}…")

            window_segs = match.get("segments", [])
            if window_segs:
                clip_start = window_segs[0].get("word_start", window_segs[0]["start"])
                clip_end   = window_segs[-1].get("word_end",   window_segs[-1]["end"])
            else:
                clip_start = match["start"]
                clip_end   = match["end"]

            # Phase 11: four-pass boundary refinement — snap, context expansion, trim.
            # segments (full transcript) is passed so context expansion can look
            # outside the window at the surrounding transcript.
            snapped_start, snapped_end = refine_clip_boundaries(
                clip_start, clip_end, segments, sentence_boundaries,
            )

            clip_filename = f"clip_{i:02d}.mp4"
            clip_path     = export_subdir / clip_filename

            success = export_clip(video_path, snapped_start, snapped_end, clip_path, padding=0.0)
            if not success:
                continue

            duration_s = round(snapped_end - snapped_start)

            # Phase 11.5: transcript excerpt — raw window text, truncated to 220 chars.
            raw_text = match.get("text", "")
            transcript_excerpt = (raw_text[:220] + "…") if len(raw_text) > 220 else raw_text

            clips.append({
                "id":               f"{transcript_id}-clip-{i:02d}",
                "label":            f"Clip {i:02d}",
                "title":            f"{keyword.capitalize()} moment {i}",
                "reason":           raw_text,
                "start":            snapped_start,
                "end":              snapped_end,
                "duration":         f"{duration_s}s",
                "rangeLabel":       f"{_fmt_ts(snapped_start)} to {_fmt_ts(snapped_end)}",
                "downloadUrl":      f"/clips/{transcript_id}/{clip_filename}",
                "clipPath":         str(clip_path),   # Phase 7: absolute path for Tauri download command
                # Phase 11.5: new fields for the redesigned clip card
                "transcriptExcerpt": transcript_excerpt,
                "isPartialMatch":    False,            # Phase 14 will set this for partial matches
            })
            # Publish each clip as soon as it's ready so the frontend can
            # display it without waiting for the remaining cuts to finish.
            _update_clip_job(job_id, clips=list(clips))

        noun = "clip" if len(clips) == 1 else "clips"
        _update_clip_job(
            job_id,
            status="completed",
            stage="done",
            clips=clips,
            message=f"Exported {len(clips)} {noun}.",
            videoDuration=video_duration,   # Phase 11.5: total video length for position bar
        )

    except GroqAuthError:
        # Phase 10: invalid or missing API key — direct user to Settings.
        _update_clip_job(
            job_id,
            status="failed",
            stage="error",
            clips=[],
            errorType="groq_auth",
            message=(
                "Could not connect to the AI service. "
                "Please check your Groq API key in Settings."
            ),
        )
    except GroqNetworkError:
        # Phase 10: no internet at the time of the Groq API call.
        _update_clip_job(
            job_id,
            status="failed",
            stage="error",
            clips=[],
            errorType="groq_network",
            message=(
                "Clipper requires an internet connection. "
                "Please check your network and try again."
            ),
        )
    except GroqServiceError:
        # Phase 10: Groq rate-limited or returning a server error.
        _update_clip_job(
            job_id,
            status="failed",
            stage="error",
            clips=[],
            errorType="groq_service",
            message="The AI service is temporarily unavailable. Please try again in a moment.",
        )
    except Exception as exc:  # noqa: BLE001
        _update_clip_job(
            job_id,
            status="failed",
            stage="error",
            clips=[],
            errorType=None,
            message=str(exc) or "Clip export failed.",
        )


# ---------------------------------------------------------------------------
# Endpoint 3 — Start clip export job (returns jobId immediately)
# ---------------------------------------------------------------------------

@app.post("/api/clips/export", status_code=202)
def export_clips(req: ExportRequest):
    """
    Kick off semantic search + ffmpeg clip cutting in a background thread.
    Returns { jobId } immediately; the frontend polls /api/clips/{jobId} for
    stage updates and final results.
    """
    job_id = str(uuid.uuid4())

    with _clip_jobs_lock:
        _clip_jobs[job_id] = {
            "status":        "running",
            "stage":         "searching",
            "cutting_index": 0,
            "cutting_total": 0,
            "message":       "Starting clip export…",
            "clips":         [],
            "errorType":     None,      # Phase 10: set to "groq_auth" / "groq_network" / "groq_service" on failure
        }

    thread = threading.Thread(
        target=_export_worker,
        args=(job_id, req.keyword, req.transcriptId, req.segments),
        daemon=True,
    )
    thread.start()

    return {"jobId": job_id}


# ---------------------------------------------------------------------------
# Endpoint 4 — Poll clip export job status
# ---------------------------------------------------------------------------

@app.get("/api/clips/{job_id}")
def get_clip_job(job_id: str):
    """
    Return the current state of a clip export job.

    While running: { status, stage, cutting_index, cutting_total, message }
    On success:    { status: "completed", stage: "done", clips: [...], message }
    On failure:    { status: "failed", stage: "error", message }
    """
    with _clip_jobs_lock:
        job = dict(_clip_jobs.get(job_id, {}))

    if not job:
        raise HTTPException(status_code=404, detail="Clip job not found.")

    return job


# ---------------------------------------------------------------------------
# Dev entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
