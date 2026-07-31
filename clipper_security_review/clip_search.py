#!/usr/bin/env python3
"""
clip_search.py — Search a video for semantically matching segments and export them as MP4 clips.

Usage:
    python clip_search.py --video /path/to/file.mp4 --query "market outlook" --top 3 --output ./clips
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import nltk
import numpy as np

nltk.download("punkt_tab", quiet=True)

# ---------------------------------------------------------------------------
# Groq API configuration
#
# GROQ_API_KEY is intentionally empty — users must supply their own key via
# the Settings panel before clip search can proceed.  The key is stored in
# ~/.clipper/settings.json (production) or <project-root>/settings.json (dev)
# and read at runtime by _get_effective_groq_key().
#
# GROQ_MODEL is the current available LLaMA model on the Groq platform.
# ---------------------------------------------------------------------------

GROQ_API_KEY = ""                              # no built-in key — user must provide their own
GROQ_MODEL   = "llama-3.1-8b-instant"         # verified available as of April 2026


# ---------------------------------------------------------------------------
# Phase 10 — Typed Groq error exceptions
#
# These exceptions are raised when a Groq API call fails, allowing the server
# to distinguish the root cause and surface the correct user-facing message.
#
# GroqAuthError    — HTTP 401 / 403: API key is invalid or rejected.
# GroqNetworkError — Connection refused / timeout: no internet at call time.
# GroqServiceError — Rate-limited (429) or server error (5xx): Groq is down.
#
# Both Groq call sites (Stage 0 query expansion and Stage 4 relevance check)
# raise these exceptions.  They propagate through find_matching_segments to
# the _export_worker in server.py, which maps each type to a distinct job
# errorType value that the frontend can act on.
# ---------------------------------------------------------------------------

class GroqAuthError(Exception):
    """Raised when the Groq API key is invalid or rejected (HTTP 401/403)."""

class GroqNetworkError(Exception):
    """Raised when the Groq API is unreachable due to a network problem."""

class GroqServiceError(Exception):
    """Raised when Groq returns a transient error (rate limit, server error)."""


def _classify_groq_error(exc: Exception) -> None:
    """Re-raise exc as the appropriate Clipper Groq error type.

    Inspects the groq library exception hierarchy and raises GroqAuthError,
    GroqNetworkError, or GroqServiceError as appropriate.  Falls back to
    GroqServiceError for any unrecognised groq exception.

    This function ALWAYS raises — it never returns normally.  Callers should
    follow it with ``raise  # pragma: no cover`` to satisfy type checkers.
    """
    import groq as groq_lib

    # 401 / 403 — invalid or revoked API key
    auth_types: tuple = (groq_lib.AuthenticationError,)
    if hasattr(groq_lib, "PermissionDeniedError"):
        auth_types = (*auth_types, groq_lib.PermissionDeniedError)
    if isinstance(exc, auth_types):
        raise GroqAuthError(
            "Could not connect to the AI service. "
            "Please check your Groq API key in Settings."
        ) from exc

    # Network / connectivity failures
    if isinstance(exc, (groq_lib.APIConnectionError, groq_lib.APITimeoutError)):
        raise GroqNetworkError(
            "Clipper requires an internet connection. "
            "Please check your network and try again."
        ) from exc

    # Everything else: rate limits, 5xx server errors, unexpected status codes
    raise GroqServiceError(
        "The AI service is temporarily unavailable. Please try again in a moment."
    ) from exc


# ---------------------------------------------------------------------------
# Phase 8 — Effective Groq key resolver
#
# If the user has entered their own Groq API key in the Settings panel it is
# stored in ~/.clipper/settings.json (production) or <project-root>/settings.json
# (dev).  When present, the user key takes precedence over the hardcoded
# testing key.  If the file does not exist, is unreadable, or the user key is
# empty, we silently fall back to GROQ_API_KEY.
#
# This function is called immediately before every Groq API request so that
# a key entered during a session is used without requiring an app restart.
# ---------------------------------------------------------------------------

def _get_effective_groq_key() -> str:
    """Return the user's Groq key from settings if set; else the hardcoded key."""
    try:
        if getattr(sys, "_MEIPASS", None):
            # Production (PyInstaller bundle) — same location as server.py uses.
            settings_path = Path.home() / ".clipper" / "settings.json"
        else:
            # Dev — project root, same as _app_data_dir() in server.py.
            settings_path = Path(__file__).resolve().parent / "settings.json"

        if settings_path.exists():
            data = json.loads(settings_path.read_text())
            user_key = data.get("groq_api_key", "").strip()
            if user_key:
                return user_key
    except Exception:
        pass
    return GROQ_API_KEY


# ---------------------------------------------------------------------------
# ffmpeg binary path
#
# When running as a PyInstaller bundle (production app), sys._MEIPASS points
# to the temporary directory where the archive is extracted.  The ffmpeg
# binary is placed there during the build (see clipper-backend.spec).
#
# In dev mode (or when running the CLI directly), falls back to whatever
# `ffmpeg` resolves to on the system PATH.
# ---------------------------------------------------------------------------

def _find_ffmpeg() -> str:
    """Return the path to the ffmpeg binary, preferring the bundled copy.

    Checks for both 'ffmpeg' (macOS/Linux) and 'ffmpeg.exe' (Windows) inside
    sys._MEIPASS so the bundled binary is found regardless of platform.
    Falls back to whatever 'ffmpeg' resolves to on the system PATH (which
    includes 'ffmpeg.exe' on Windows due to PATHEXT resolution).
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        for name in ("ffmpeg", "ffmpeg.exe"):
            candidate = Path(meipass) / name
            if candidate.exists():
                return str(candidate)
    return "ffmpeg"

FFMPEG_BIN = _find_ffmpeg()


# ---------------------------------------------------------------------------
# Sentence-transformer model — lazy singleton (Phase 6)
#
# Loading SentenceTransformer is expensive (~1–3 seconds).  We keep a single
# module-level instance so it is loaded at most once per process regardless
# of how many searches are run.  _get_embed_model() is the only safe way to
# access the model — it initialises the instance on first call and returns
# the cached instance on every subsequent call.
# ---------------------------------------------------------------------------

_embed_model = None   # type: ignore[assignment]  # SentenceTransformer | None


def _get_embed_model():
    """
    Return the shared sentence-transformer model, loading it on first call.

    Model: multi-qa-MiniLM-L6-cos-v1 (384-dimensional embeddings)
    Thread-safe for read access after the first call completes.
    """
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        print("[model] Loading sentence-transformer (multi-qa-MiniLM-L6-cos-v1)…")
        _embed_model = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")
        print("[model] Sentence-transformer ready.")
    return _embed_model


# ---------------------------------------------------------------------------
# Cross-encoder model — lazy singleton (Phase 9)
#
# Previously the cross-encoder was instantiated fresh inside every call to
# find_matching_segments, adding ~1–2 s of cold-start latency per search.
# Like _embed_model, we now keep a single module-level instance and
# initialise it on first access via _get_cross_encoder_model().
# preload_models() initialises both singletons at app startup so neither
# model incurs a cold-start delay during the first search of the session.
# ---------------------------------------------------------------------------

_cross_encoder_model = None  # type: ignore[assignment]  # CrossEncoder | None


def _get_cross_encoder_model():
    """
    Return the shared cross-encoder model, loading it on first call.

    Model: cross-encoder/ms-marco-MiniLM-L-6-v2
    Thread-safe for read access after the first call completes.
    """
    global _cross_encoder_model
    if _cross_encoder_model is None:
        from sentence_transformers.cross_encoder import CrossEncoder
        print("[model] Loading cross-encoder (ms-marco-MiniLM-L-6-v2)…")
        _cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        print("[model] Cross-encoder ready.")
    return _cross_encoder_model


def preload_models() -> None:
    """Eagerly load both ML models into memory.

    Called once at app startup (Phase 9 loading screen) so that the first
    clip search is instant — both models are warm before the user loads a
    video.  Safe to call multiple times; subsequent calls are no-ops because
    the singletons are already initialised.
    """
    _get_embed_model()
    _get_cross_encoder_model()


# ---------------------------------------------------------------------------
# Embedding serialization helpers (Phase 6)
#
# Embeddings are stored inside the transcript cache JSON as a base64-encoded
# blob of float32 bytes.  This avoids a separate .npy file and keeps all
# cached data for a video in a single file.
#
# Format stored under the "embeddings" key:
#   {
#     "version":     1,
#     "model":       "multi-qa-MiniLM-L6-cos-v1",
#     "window_size": 4,
#     "step":        2,
#     "shape":       [N, 384],
#     "data":        "<base64-encoded float32 bytes>"
#   }
# ---------------------------------------------------------------------------

_EMBED_MODEL_NAME = "multi-qa-MiniLM-L6-cos-v1"


def _embeddings_to_cache(embeddings_tensor, window_size: int, step: int) -> dict:
    """
    Serialise a (N, D) sentence-transformer embedding tensor for JSON storage.

    Args:
        embeddings_tensor: torch.Tensor of shape (N, D), dtype float32 (or
                           any dtype — it is cast to float32 before encoding).
        window_size:       The window_size parameter used when building windows.
        step:              The step parameter used when building windows.

    Returns:
        Dict suitable for storing as the "embeddings" value in the cache JSON.
    """
    import base64
    import numpy as np

    arr = embeddings_tensor.cpu().numpy().astype(np.float32)
    encoded = base64.b64encode(arr.tobytes()).decode("ascii")
    return {
        "version":     1,
        "model":       _EMBED_MODEL_NAME,
        "window_size": window_size,
        "step":        step,
        "shape":       list(arr.shape),
        "data":        encoded,
    }


def _embeddings_from_cache(cache_dict: dict):
    """
    Deserialise embeddings from a cache dict produced by _embeddings_to_cache().

    Returns a torch.Tensor of shape (N, D) on CPU, or raises ValueError if the
    cache dict is malformed.
    """
    import base64
    import numpy as np
    import torch

    try:
        shape = tuple(cache_dict["shape"])
        raw   = base64.b64decode(cache_dict["data"])
        arr   = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        return torch.from_numpy(arr)
    except Exception as exc:
        raise ValueError(f"Could not deserialise cached embeddings: {exc}") from exc


# ---------------------------------------------------------------------------
# Partial content hash (Phase 5)
#
# The cache key is derived from the *content* of the video file, not its path.
# This means:
#   - Moving or renaming the file does NOT cause a cache miss.
#   - Two files with the same filename but different content get different keys.
#   - The hash runs in under 2 ms regardless of file size.
#
# Algorithm: read first 64 KB + last 64 KB + exact byte size → blake2b-128.
# ---------------------------------------------------------------------------

def compute_partial_hash(video_path: Path) -> str:
    """
    Compute a fast partial content hash of a video file.

    Reads the first 64 KB and last 64 KB of the file, then appends the
    exact byte size as an 8-byte little-endian integer before hashing with
    Python's built-in blake2b (digest_size=16, giving a 32-char hex string).

    For files <= 64 KB only the head is read; there is no separate tail.
    The function completes in under 2 milliseconds on any file regardless of
    size, because the number of bytes read is bounded to 128 KB maximum.

    Returns:
        A 32-character lowercase hexadecimal string.
    """
    import hashlib

    CHUNK = 65536  # 64 KB

    file_size = video_path.stat().st_size
    hasher = hashlib.blake2b(digest_size=16)

    with open(video_path, "rb") as f:
        # Always hash the first 64 KB (or the full file if smaller)
        hasher.update(f.read(CHUNK))

        # Hash the last 64 KB only if the file extends beyond the first chunk
        if file_size > CHUNK:
            f.seek(file_size - CHUNK)
            hasher.update(f.read(CHUNK))

    # Include the exact byte size so that two files with identical partial
    # content but different lengths (pathological edge case) still differ.
    hasher.update(file_size.to_bytes(8, "little"))

    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# Pipeline constants
# ---------------------------------------------------------------------------

DEFAULT_COSINE_THRESHOLD = 0.45   # minimum raw cosine similarity to pass Stage 1
DEFAULT_MAX_SILENCE_GAP  = 2.5    # seconds — reject windows with longer consecutive silence
#                                   NOTE: raised from 1.5 → 2.5 because Whisper segment
#                                   end-times routinely include 1–3 s of trailing silence
#                                   before the next segment, causing false rejections.
DEFAULT_MIN_CLIP_GAP     = 3.0    # seconds — minimum spacing between any two exported clips
DEFAULT_OVERLAP_THRESHOLD = 0.5   # fraction of shorter clip's duration to trigger dedup
DEFAULT_CE_THRESHOLD     = -5.0   # minimum cross-encoder logit to pass Stage 3
#                                   NOTE: ms-marco-MiniLM-L-6-v2 returns raw logits, NOT
#                                   probabilities.  For speech transcript text the logits
#                                   land in [-6, +2] even for highly relevant content.
#                                   The previous threshold of 0.0 eliminated *everything*.
#                                   -5.0 only rejects truly irrelevant windows.


# ---------------------------------------------------------------------------
# Sliding window helpers (merged from window.py)
# ---------------------------------------------------------------------------

DEFAULT_WINDOW_SIZE = 4
DEFAULT_STEP = 2


def get_sentence_boundaries(segments: list[dict]) -> list[dict]:
    """
    Derive sentence boundary timestamps directly from Whisper segment data.

    A boundary is placed at the end of a segment when either:
    - The segment's text ends with a terminal punctuation mark ('.', '?', or '!'), OR
    - The time gap to the next segment's first word is >= 0.5 seconds (natural pause), OR
    - It is the final segment in the transcript.

    Returns a sorted list of boundary dicts:
        {
            "boundary_end":  float  # word_end time of the terminating segment
            "next_start":    float  # word_start of the first segment of the next sentence
                                    # (equals boundary_end for the last segment)
        }

    These boundary times are used to:
      1. Align clip start/end to complete spoken sentences.
      2. Extend clips by --padding seconds only up to a clean sentence edge.
    """
    if not segments:
        return []

    boundaries = []

    for i, seg in enumerate(segments):
        seg_end = seg.get("word_end", seg["end"])
        text = seg["text"].strip()

        is_punct_boundary = bool(text) and text[-1] in ('.', '?', '!')

        if i + 1 < len(segments):
            next_seg = segments[i + 1]
            next_start = next_seg.get("word_start", next_seg["start"])
            gap = next_start - seg_end
            is_gap_boundary = gap >= 0.5
        else:
            # Final segment is always a boundary
            next_start = seg_end
            is_gap_boundary = True

        if is_punct_boundary or is_gap_boundary:
            boundaries.append({
                "boundary_end": seg_end,
                "next_start": next_start,
            })

    return sorted(boundaries, key=lambda b: b["boundary_end"])


def build_windows(segments: list[dict], window_size: int = DEFAULT_WINDOW_SIZE, step: int = DEFAULT_STEP) -> list[dict]:
    """
    Merge Whisper segments into overlapping windows for semantic search.

    Segments are first grouped into whole sentences using NLTK sentence tokenization,
    then combined into sliding windows. `window_size` and `step` count sentences,
    not raw Whisper segments.

    Args:
        segments:    List of Whisper segment dicts with 'start', 'end', and 'text' keys.
        window_size: Number of consecutive sentences to merge into one window.
        step:        Number of sentences to advance between windows.

    Returns:
        List of window dicts, each with 'start', 'end', 'text', and 'segments' keys.
    """
    if not segments:
        return []

    # Step 1: Join all segment texts into one string, tracking char offsets -> segment index
    combined = ""
    offset_map = []  # list of (start_char, end_char, segment_index)
    for idx, seg in enumerate(segments):
        text = seg["text"]
        if not text:
            continue
        if combined:
            combined += " "
        start_char = len(combined)
        combined += text
        end_char = len(combined)
        offset_map.append((start_char, end_char, idx))

    if not combined:
        return []

    # Step 2: Sentence-tokenize the combined string
    sentence_texts = nltk.sent_tokenize(combined)

    # Rebuild sentences with character offsets
    sentences = []
    search_from = 0
    for sent_text in sentence_texts:
        pos = combined.find(sent_text, search_from)
        if pos == -1:
            continue
        sentences.append({
            "start_char": pos,
            "end_char": pos + len(sent_text),
            "text": sent_text,
        })
        search_from = pos + len(sent_text)

    if not sentences:
        return []

    # Step 3: Map each sentence back to its constituent segments via the offset map
    def get_segments_for_sentence(sent_start: int, sent_end: int) -> list:
        matched = []
        for s_char, e_char, seg_idx in offset_map:
            if s_char < sent_end and e_char > sent_start:
                matched.append(segments[seg_idx])
        return matched

    sentence_objects = []
    for sent in sentences:
        matched_segs = get_segments_for_sentence(sent["start_char"], sent["end_char"])
        if not matched_segs:
            continue
        sentence_objects.append({
            "start": matched_segs[0]["start"],
            "end": matched_segs[-1]["end"],
            "text": sent["text"],
            "segments": matched_segs,
        })

    if not sentence_objects:
        return []

    def _merge_sentence_objects(sents: list) -> dict:
        """Combine a list of sentence objects into a single window dict."""
        all_segs = []
        seen_ids = set()
        for so in sents:
            for seg in so["segments"]:
                sid = id(seg)
                if sid not in seen_ids:
                    all_segs.append(seg)
                    seen_ids.add(sid)
        return {
            "start": sents[0]["start"],
            "end": sents[-1]["end"],
            "text": " ".join(so["text"] for so in sents),
            "segments": all_segs,
        }

    # Step 4: Build sliding windows over sentence objects
    if len(sentence_objects) <= window_size:
        return [_merge_sentence_objects(sentence_objects)]

    windows = []
    i = 0
    while i < len(sentence_objects):
        window_sents = sentence_objects[i : i + window_size]
        text = " ".join(so["text"] for so in window_sents)
        if text:
            windows.append(_merge_sentence_objects(window_sents))
        i += step

    return windows


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def format_timestamp(seconds: float) -> str:
    """Convert a float number of seconds to HH:MM:SS string."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def check_ffmpeg() -> None:
    """Verify ffmpeg is available on the system before doing any work."""
    try:
        subprocess.run([FFMPEG_BIN, "-version"], capture_output=True, check=True)
    except FileNotFoundError:
        print("Error: ffmpeg not found. Install it and ensure it is in your PATH.")
        print("  macOS:  brew install ffmpeg")
        print("  Linux:  sudo apt install ffmpeg")
        sys.exit(1)
    except subprocess.CalledProcessError:
        print("Error: ffmpeg is installed but returned an error. Check your installation.")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Transcription (unchanged — do not modify)
# ---------------------------------------------------------------------------

def _transcript_cache_path(video_path: Path, whisper_model: str) -> Path:
    """
    Return the path to the transcript cache file for a given video.

    Phase 5: the cache key is now a *partial content hash* of the video
    (see compute_partial_hash), not a hash of the file path.  This means:
      - Moving or renaming the file does NOT cause a cache miss.
      - Two files with the same name but different content get different keys.

    Cache location:
      Production (PyInstaller sidecar): ~/.clipper/transcripts/
      Dev (plain Python / uvicorn):     <project_root>/transcripts/

    Filename format: {content_hash}.{whisper_model}.json
    The model name is included so that re-transcribing with a different model
    correctly produces a new cache entry.
    """
    content_hash = compute_partial_hash(video_path)

    if getattr(sys, "_MEIPASS", None):
        cache_dir = Path.home() / ".clipper" / "transcripts"
    else:
        cache_dir = Path(__file__).resolve().parent / "transcripts"

    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{content_hash}.{whisper_model}.json"


def transcribe_video(video_path: Path, whisper_model: str = "small") -> list:
    """
    Transcribe the video using Whisper, with content-hash-keyed caching.

    Phase 5: cache key is now a partial content hash of the video file (see
    compute_partial_hash / _transcript_cache_path).  Moving or renaming the
    source file does NOT invalidate the cache.

    Cache format (Phase 5+):
        {
            "version": 1,
            "segments": [ {start, end, text, word_start?, word_end?}, ... ],
            "embeddings": null       ← Phase 6 will populate this field
        }

    Backward compatibility: if the cache file contains a plain JSON array
    (written by an earlier version), it is read correctly and upgraded to the
    new format on the next write.  Old path-keyed cache files are never
    matched by the new content-hash key, so they are silently ignored.

    Returns:
        List of segment dicts: {start, end, text, [word_start, word_end]}.
        The user's original video directory is never written to.
    """
    cache_path = _transcript_cache_path(video_path, whisper_model)

    # ── Cache hit: load and return immediately ─────────────────────────────
    if cache_path.exists():
        print(f"[cache] Loading cached transcription from {cache_path.name}")
        with open(cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        # Support both old format (plain list) and new format (dict with "segments")
        if isinstance(raw, list):
            segments = raw
            print(f"[cache] Note: cache file is in legacy format — "
                  f"it will be upgraded on the next transcription run.")
        else:
            segments = raw.get("segments", [])

        if segments and "word_start" not in segments[0]:
            print(f"[cache] Note: cached transcription lacks word-level timestamps. "
                  f"Delete {cache_path.name} and re-run for more precise clip boundaries.")

        return segments

    # ── Cache miss: run Whisper and save result ────────────────────────────
    # Import here so startup is fast even if whisper is slow to load
    import whisper

    print(f"[transcribe] Loading Whisper {whisper_model} model...")
    model = whisper.load_model(whisper_model)

    print(f"[transcribe] Transcribing {video_path.name} — this may take a few minutes...")
    result = model.transcribe(str(video_path), word_timestamps=True)

    # Extract segment-level data with word-level timestamps for precise boundaries
    segments = []
    for seg in result["segments"]:
        words = seg.get("words", [])
        segment_data = {
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"].strip(),
        }
        if words:
            segment_data["word_start"] = words[0].get("start", seg["start"])
            segment_data["word_end"] = words[-1].get("end", seg["end"])
        segments.append(segment_data)

    # Write cache in the Phase 5+ forward-compatible format.
    # The "embeddings" key is reserved for Phase 6 — do not populate it here.
    cache_data = {
        "version": 1,
        "segments": segments,
        "embeddings": None,   # Phase 6 will store pre-computed embeddings here
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, indent=2)
    print(f"[cache] Transcription saved to {cache_path.name}")

    return segments


def compute_and_cache_window_embeddings(
    video_path: Path,
    whisper_model: str,
    segments: list,
    window_size: int = DEFAULT_WINDOW_SIZE,
    step: int = DEFAULT_STEP,
) -> tuple:
    """
    Build sliding windows from transcript segments and return their embeddings.

    Phase 6: embeddings are stored alongside the transcript in the cache file
    under the "embeddings" key.  On first call the embeddings are computed and
    saved; on every subsequent call they are loaded from cache — skipping the
    sentence-transformer encode step entirely.

    Validation on cache load:
        - window count must match len(windows) rebuilt from current segments
        - window_size, step, and model name must match the stored values
    If any check fails (mismatch or corruption), embeddings are recomputed and
    the cache is overwritten — this is non-fatal and transparent to the caller.

    Args:
        video_path:    Path to the source video (used to locate the cache file).
        whisper_model: Whisper model name used for transcription (part of the
                       cache filename — must match the transcription run).
        segments:      Whisper segment list (output of transcribe_video).
        window_size:   Sentences per sliding window (default 4).
        step:          Step size between windows in sentences (default 2).

    Returns:
        (windows, embeddings_tensor)
        - windows:           list of window dicts (start, end, text, segments)
        - embeddings_tensor: torch.Tensor of shape (N, 384) on CPU,
                             or None if segments produced no windows.
    """
    windows = build_windows(segments, window_size, step)
    if not windows:
        return windows, None

    cache_path = _transcript_cache_path(video_path, whisper_model)

    # ── Try to load from cache ────────────────────────────────────────────────
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                raw = json.load(f)

            if isinstance(raw, dict):
                emb_cache = raw.get("embeddings")
                if (
                    emb_cache is not None
                    and emb_cache.get("model")       == _EMBED_MODEL_NAME
                    and emb_cache.get("window_size") == window_size
                    and emb_cache.get("step")        == step
                    and emb_cache.get("shape", [0])[0] == len(windows)
                ):
                    embeddings = _embeddings_from_cache(emb_cache)
                    print(
                        f"[cache] Loaded cached embeddings for {len(windows)} windows "
                        f"({embeddings.shape[1]}-dim, window_size={window_size}, step={step})."
                    )
                    return windows, embeddings
                else:
                    if emb_cache is None:
                        print("[cache] No embeddings in cache — computing now.")
                    else:
                        print("[cache] Cached embeddings are stale or mismatched — recomputing.")
        except Exception as load_exc:
            print(f"[cache] Warning: could not read embedding cache ({load_exc}) — recomputing.")

    # ── Cache miss: compute embeddings ────────────────────────────────────────
    texts = [w["text"] for w in windows]
    print(
        f"[embeddings] Computing embeddings for {len(windows)} windows "
        f"(window_size={window_size}, step={step})…"
    )
    embed_model    = _get_embed_model()
    embeddings     = embed_model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    print(f"[embeddings] Done — shape {tuple(embeddings.shape)}.")

    # ── Write embeddings into the existing cache file ─────────────────────────
    try:
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, dict):
                # Upgrade legacy list format
                raw = {"version": 1, "segments": raw, "embeddings": None}
        else:
            # Create a minimal cache file if transcribe_video hasn't run yet
            # (should not normally happen, but guards against race conditions).
            raw = {"version": 1, "segments": segments, "embeddings": None}

        raw["embeddings"] = _embeddings_to_cache(embeddings, window_size, step)

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=2)
        print(f"[cache] Embeddings saved to {cache_path.name}.")
    except Exception as save_exc:
        # Non-fatal — embeddings will be recomputed on the next run
        print(f"[cache] Warning: could not save embeddings to cache ({save_exc}).")

    return windows, embeddings


def print_transcription(segments: list) -> None:
    """Print a human-readable transcription to stdout."""
    print("\n=== Transcription ===")
    for seg in segments:
        ts = format_timestamp(seg["start"])
        print(f"[{ts}] {seg['text']}")


# ---------------------------------------------------------------------------
# Stage 0 — Query expansion via Groq
# ---------------------------------------------------------------------------

def expand_query_with_groq(query: str, groq_api_key: str | None = None) -> str:
    """
    Use Groq's LLaMA to expand the query into richer search terms.

    Uses the module-level GROQ_API_KEY constant.  The `groq_api_key` parameter
    is kept for backwards compatibility but is ignored — the hard-coded constant
    always takes precedence.  Returns the original query unchanged if the key is
    not yet filled in, or if the API call fails.
    """
    key = _get_effective_groq_key()   # Phase 8: user key takes precedence
    if not key or key.startswith("gsk_FILL_IN"):
        print("[query] GROQ_API_KEY not configured — skipping query expansion.")
        return query

    import groq as groq_lib

    try:
        client = groq_lib.Groq(api_key=key)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a search query expander for video transcript search. "
                        "Given a search phrase, output 6-8 semantically related terms or short phrases "
                        "that might appear in spoken language in a transcript on this topic. "
                        "Output only the terms, comma-separated, on a single line. "
                        "No explanations, no numbering."
                    ),
                },
                {"role": "user", "content": query},
            ],
        )
        expanded_terms = response.choices[0].message.content.strip()
        expanded_query = f"{query}, {expanded_terms}"
        print(f'[query] Expanded query via Groq ({GROQ_MODEL}): "{expanded_query}"')
        return expanded_query
    except (GroqAuthError, GroqNetworkError, GroqServiceError):
        # Already a typed Clipper error — propagate immediately (hard stop).
        raise
    except groq_lib.APIError as e:
        # Phase 10: classify raw groq library errors into typed Clipper errors.
        # _classify_groq_error always raises, so this path never returns.
        _classify_groq_error(e)
        raise  # pragma: no cover
    except Exception as e:
        # Non-groq exception (e.g. JSON/network glitch not from the groq lib) —
        # graceful degradation: fall back to the original query so the rest of
        # the pipeline can still run.
        print(f"[query] Warning: Groq expansion failed ({e}). Using original query.")
        return query


# ---------------------------------------------------------------------------
# Stage 2 — Silence check
# ---------------------------------------------------------------------------

def check_excessive_silence(
    window_segments: list,
    clip_start: float,
    clip_end: float,
    max_gap: float = DEFAULT_MAX_SILENCE_GAP,
) -> bool:
    """
    Returns True if the clip contains more than `max_gap` seconds of consecutive
    silence, defined as gaps between Whisper segment word boundaries.

    Uses word_start / word_end timestamps from each segment (populated by Whisper
    when word_timestamps=True). Falls back to segment start/end when absent.

    A clip is also rejected if it contains no segments at all.

    NOTE: max_gap defaults to DEFAULT_MAX_SILENCE_GAP (2.5 s).  Whisper segment
    end-times routinely include 1–3 s of trailing silence before the next segment
    starts, so the original 1.5 s default caused widespread false rejections.
    """
    # Collect segments that overlap with [clip_start, clip_end]
    clip_segs = [
        seg for seg in window_segments
        if seg["end"] > clip_start and seg["start"] < clip_end
    ]

    if not clip_segs:
        print(f"    [silence] REJECT: no segments overlap [{clip_start:.1f}s, {clip_end:.1f}s]")
        return True  # No speech whatsoever — reject

    clip_segs = sorted(clip_segs, key=lambda s: s["start"])

    # Gap from clip_start to first spoken word
    first_word_start = clip_segs[0].get("word_start", clip_segs[0]["start"])
    leading_gap = first_word_start - clip_start
    if leading_gap > max_gap:
        print(f"    [silence] REJECT: {leading_gap:.2f}s leading silence > {max_gap}s")
        return True

    # Gaps between consecutive segments
    for i in range(len(clip_segs) - 1):
        curr_end   = clip_segs[i].get("word_end",   clip_segs[i]["end"])
        next_start = clip_segs[i + 1].get("word_start", clip_segs[i + 1]["start"])
        mid_gap = next_start - curr_end
        if mid_gap > max_gap:
            print(f"    [silence] REJECT: {mid_gap:.2f}s internal gap between seg {i} and {i+1} > {max_gap}s")
            return True

    # Gap from last spoken word to clip_end
    last_word_end = clip_segs[-1].get("word_end", clip_segs[-1]["end"])
    trailing_gap = clip_end - last_word_end
    if trailing_gap > max_gap:
        print(f"    [silence] REJECT: {trailing_gap:.2f}s trailing silence > {max_gap}s")
        return True

    return False


# ---------------------------------------------------------------------------
# Stage 4 — Groq LLM relevance judgment
# ---------------------------------------------------------------------------

def groq_relevance_check(
    query: str,
    text: str,
    groq_api_key: str = "",   # kept for signature compatibility; hard-coded key is used
) -> tuple[bool, str]:
    """
    Ask the Groq LLM (GROQ_MODEL) whether `text` is relevant to `query`.

    Uses the module-level GROQ_API_KEY constant.  The `groq_api_key` parameter
    is retained for backwards compatibility but is ignored.

    Returns (is_relevant: bool, justification: str).

    Phase 10: raises GroqAuthError, GroqNetworkError, or GroqServiceError when
    the Groq API call fails with a classifiable error.  These are hard stops —
    the caller (Stage 4 in find_matching_segments) re-raises them immediately
    without falling back to the cross-encoder result.  Other exceptions (e.g.
    JSON parse errors on the response body) are still propagated as-is so the
    caller can fall back gracefully.
    """
    import groq as groq_lib

    client = groq_lib.Groq(api_key=_get_effective_groq_key())  # Phase 8

    # Phase 11: the prompt now asks two questions:
    #   1. Is this excerpt relevant to the search query?
    #   2. Can it stand alone — would a viewer who has never seen the rest of
    #      the video understand it fully, without missing critical context?
    # A clip passes only if BOTH are true.  The returned boolean is the AND
    # of the two fields; callers continue to receive a single bool.
    prompt = (
        f'Search query: "{query}"\n\n'
        f'Transcript excerpt:\n"""\n{text}\n"""\n\n'
        "Answer two questions about this transcript excerpt:\n"
        "1. Is it relevant to the search query above?\n"
        "2. Can it stand alone — would a viewer who has NOT seen any other part "
        "of the video understand it fully, without missing critical context? "
        "The clip does not need to define every concept, but it must not depend "
        "on something said before or after it in the original video.\n\n"
        "Respond with ONLY a JSON object — no markdown, no explanation outside the JSON.\n"
        'Format: {"relevant": true, "standalone": true, "justification": "one sentence"}\n'
        "A clip is accepted only if BOTH relevant and standalone are true."
    )
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=120,
        )
    except (GroqAuthError, GroqNetworkError, GroqServiceError):
        # Already classified — propagate immediately.
        raise
    except groq_lib.APIError as e:
        # Phase 10: classify raw groq library errors.
        _classify_groq_error(e)
        raise  # pragma: no cover

    raw = response.choices[0].message.content.strip()

    # Strip optional markdown code fences
    if "```" in raw:
        parts = raw.split("```")
        raw = parts[1].strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()

    data = json.loads(raw)
    # Phase 11: clip passes Stage 4 only if BOTH relevant AND standalone are true.
    # standalone defaults to True when absent (backward-compatible with older
    # model responses that only returned the "relevant" field).
    is_relevant   = bool(data.get("relevant",   False))
    is_standalone = bool(data.get("standalone", True))
    passes        = is_relevant and is_standalone
    justification = str(data.get("justification", ""))
    if is_relevant and not is_standalone:
        justification = f"[standalone: FAIL] {justification}"
    return passes, justification


# ---------------------------------------------------------------------------
# Stage 5 — Deduplication and gap enforcement
# ---------------------------------------------------------------------------

def deduplicate_and_space(
    candidates: list,
    overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD,
    min_gap: float = DEFAULT_MIN_CLIP_GAP,
) -> list:
    """
    Two-pass filter applied after all relevance gates have been cleared:

    Pass 1 — Overlap deduplication
        If two candidate windows share more than `overlap_threshold` of the
        shorter clip's duration, keep only the higher-scoring one.
        Processing in descending score order ensures the better clip is always
        retained.

    Pass 2 — Minimum gap enforcement
        After deduplication, reject any clip whose time range is closer than
        `min_gap` seconds to an already-retained clip (again processed in score
        order so lower-scoring nearby clips are dropped first).
    """
    # Sort by score descending so we always prefer the better clip on conflict
    sorted_cands = sorted(candidates, key=lambda x: x["score"], reverse=True)

    # Pass 1: overlap deduplication
    deduped: list = []
    for cand in sorted_cands:
        c_start, c_end = cand["start"], cand["end"]
        c_dur = c_end - c_start
        overlapping = False
        for kept in deduped:
            k_start, k_end = kept["start"], kept["end"]
            k_dur = k_end - k_start
            intersection = max(0.0, min(c_end, k_end) - max(c_start, k_start))
            min_dur = min(c_dur, k_dur) if min(c_dur, k_dur) > 1e-6 else 1e-6
            if intersection / min_dur > overlap_threshold:
                overlapping = True
                break
        if not overlapping:
            deduped.append(cand)

    # Pass 2: minimum gap enforcement (still in score order)
    spaced: list = []
    for cand in deduped:
        c_start, c_end = cand["start"], cand["end"]
        too_close = False
        for kept in spaced:
            k_start, k_end = kept["start"], kept["end"]
            # Gap between the two intervals (negative means they overlap)
            gap = max(c_start, k_start) - min(c_end, k_end)
            if gap < min_gap:
                too_close = True
                break
        if not too_close:
            spaced.append(cand)

    return spaced


# ---------------------------------------------------------------------------
# Main matching pipeline
# ---------------------------------------------------------------------------

def find_matching_segments(
    segments: list,
    query: str,
    top_n: int | None,
    threshold: float | None = None,
    groq_api_key: str | None = None,        # kept for signature compatibility; ignored
    precomputed_embeddings=None,            # Phase 6: (N, D) tensor loaded from cache
) -> list:
    """
    Five-stage relevance pipeline followed by deduplication.

    Stage 0 — Query expansion (Groq, optional)
        The search query is expanded into related terms using GROQ_MODEL.
        Expansion is used only for BM25 hybrid scoring, not for the cosine gate.

    Stage 1 — Cosine similarity gate (absolute threshold, default 0.45)
        Only windows whose raw cosine similarity to the query meets or exceeds
        the threshold are promoted. Z-score normalization is NOT used for
        thresholding; the absolute value is preserved so that unrelated content
        cannot pass simply by being the "least bad" option.

    Stage 2 — Silence rejection
        Windows with more than DEFAULT_MAX_SILENCE_GAP seconds (2.5 s) of
        consecutive silence are discarded. The threshold was raised from the
        previous 1.5 s because Whisper segment end-times routinely include
        1–3 s of trailing silence before the next segment, causing false rejects.

    Stage 3 — Cross-encoder gate (score > DEFAULT_CE_THRESHOLD = -5.0)
        The cross-encoder (ms-marco-MiniLM-L-6-v2) scores the query against each
        candidate's full text.  Only candidates with a raw logit above -5.0 pass.

        IMPORTANT: the model returns raw logits in approximately [-10, +10].
        For spoken-language transcripts (filler words, incomplete sentences, topic
        drift across 4-sentence windows), even highly relevant content scores in
        the range [-4, +2].  The previous threshold of 0.0 eliminated virtually
        every transcript candidate — this was the primary cause of zero results.

    Stage 4 — Groq LLM relevance judgment (requires GROQ_API_KEY)
        The Groq API (GROQ_MODEL) is asked to return {"relevant": true/false}
        for each surviving candidate.  Only relevant: true clips continue.
        If the Groq API is unavailable or GROQ_API_KEY is not filled in, this
        stage is skipped and the cross-encoder result is trusted.

    Stage 5 — Deduplication + gap enforcement
        Clips that share > 50 % of the shorter clip's duration with a
        higher-scoring clip are removed.  Clips within 3 s of another retained
        clip are also removed.

    top_n cap
        If top_n is not None, at most top_n clips are returned.  top_n is a cap,
        never a quota — zero clips may be returned if none are relevant.

    precomputed_embeddings (Phase 6)
        If provided, this (N, D) tensor is used directly for Stage 1 instead of
        re-encoding the window texts.  The order must match `segments`.
        When None (default), embeddings are computed fresh as before.
    """
    from sentence_transformers import util
    from rank_bm25 import BM25Okapi

    cosine_threshold = threshold if threshold is not None else DEFAULT_COSINE_THRESHOLD

    # ── Stage 0: Query expansion for BM25 keyword matching ────────────────────
    original_query  = query
    expanded_query  = expand_query_with_groq(query)          # uses GROQ_API_KEY internally

    # ── Stage 1a: Encode and compute raw cosine similarity ────────────────────
    print(f"\n[pipeline] ── Stage 0 complete. Starting Stage 1 ──────────────────────────────")

    embed_model = _get_embed_model()   # lazy singleton — never reloads mid-session

    if precomputed_embeddings is not None:
        # Phase 6 fast path: skip encode, use cache-loaded embeddings directly.
        print(f"[search] Using {len(segments)} pre-computed window embeddings (cache hit).")
        segment_embeddings = precomputed_embeddings
    else:
        print(f"[search] Encoding {len(segments)} windows with sentence-transformers "
              f"({_EMBED_MODEL_NAME})…")
        texts              = [seg["text"] for seg in segments]
        segment_embeddings = embed_model.encode(texts, convert_to_tensor=True, show_progress_bar=False)

    texts           = [seg["text"] for seg in segments]
    query_embedding = embed_model.encode(original_query, convert_to_tensor=True)

    # Cached embeddings are always deserialised to CPU (numpy → torch).
    # If the model is running on GPU (CUDA or Apple MPS), the query embedding
    # lands on GPU while the cached tensor stays on CPU — causing the
    # "expected GPU but got CPU" error in cos_sim.  Move both to the same device.
    if segment_embeddings.device != query_embedding.device:
        segment_embeddings = segment_embeddings.to(query_embedding.device)

    cosine_scores = util.cos_sim(query_embedding, segment_embeddings)[0].cpu().numpy()

    # BM25 scores (used only for composite ranking, NOT for the threshold gate)
    tokenized_corpus = [text.lower().split() for text in texts]
    bm25             = BM25Okapi(tokenized_corpus)
    bm25_scores      = np.array(bm25.get_scores(expanded_query.lower().split()))

    def _zscore(arr: np.ndarray) -> np.ndarray:
        mu, sigma = arr.mean(), arr.std()
        if sigma < 1e-9:
            return np.zeros_like(arr)
        return (arr - mu) / sigma

    # Composite rank score for ordering within passing candidates
    rank_scores = 0.6 * _zscore(cosine_scores) + 0.4 * _zscore(bm25_scores)

    # Debug: print top-10 cosine scores before gating
    top_cosine_idx = np.argsort(cosine_scores)[::-1][:10]
    print(f"[search] Top-10 cosine scores before Stage 1 gate (threshold={cosine_threshold:.2f}):")
    for rank, idx in enumerate(top_cosine_idx, 1):
        snippet = texts[idx][:60].replace("\n", " ")
        print(f"  #{rank:2d} idx={idx:3d} cosine={cosine_scores[idx]:.4f} "
              f"rank_score={rank_scores[idx]:.4f}  \"{snippet}\"")

    # ── Stage 1b: Apply absolute cosine threshold ──────────────────────────────
    print(f"\n[pipeline] ── Stage 1 (cosine >= {cosine_threshold:.2f}) ───────────────────────")
    stage1_candidates = []
    for i, (cscore, rscore) in enumerate(zip(cosine_scores, rank_scores)):
        if cscore >= cosine_threshold:
            stage1_candidates.append({
                **segments[i],
                "score":        float(cscore),   # exposed score = raw cosine
                "_rank_score":  float(rscore),   # internal ordering score
                "_cosine":      float(cscore),
            })

    print(f"[search] Stage 1 passed: {len(stage1_candidates)} / {len(segments)} windows "
          f"(cosine >= {cosine_threshold:.2f}).")
    if stage1_candidates:
        scores_s1 = sorted([c["score"] for c in stage1_candidates], reverse=True)
        print(f"  Score range: min={scores_s1[-1]:.4f}  max={scores_s1[0]:.4f}  "
              f"median={scores_s1[len(scores_s1)//2]:.4f}")

    if not stage1_candidates:
        print("[pipeline] STOPPED at Stage 1 — no windows meet cosine threshold.")
        print(f"  Best cosine score was {float(cosine_scores.max()):.4f}; "
              f"threshold is {cosine_threshold:.2f}.")
        print("  Try: --threshold 0.30 (or lower) to widen the gate.")
        return []

    # ── Stage 2: Silence rejection ─────────────────────────────────────────────
    print(f"\n[pipeline] ── Stage 2 (silence check, max_gap={DEFAULT_MAX_SILENCE_GAP}s) ─────")
    stage2_candidates = []
    silence_rejected = 0
    for c in stage1_candidates:
        rejected = check_excessive_silence(c.get("segments", []), c["start"], c["end"])
        if rejected:
            silence_rejected += 1
        else:
            stage2_candidates.append(c)

    print(f"[search] Stage 2 passed: {len(stage2_candidates)} / {len(stage1_candidates)} "
          f"(removed {silence_rejected} windows with >{DEFAULT_MAX_SILENCE_GAP}s silence).")

    if not stage2_candidates:
        print("[pipeline] STOPPED at Stage 2 — all windows rejected by silence check.")
        print(f"  Tip: raise DEFAULT_MAX_SILENCE_GAP above {DEFAULT_MAX_SILENCE_GAP}s "
              f"if the video has natural pauses between topics.")
        return []

    # ── Stage 3: Cross-encoder gate (raw logit > DEFAULT_CE_THRESHOLD) ────────
    # Sort by rank score so the cross-encoder evaluates the most promising first
    stage2_candidates.sort(key=lambda x: x["_rank_score"], reverse=True)
    print(f"\n[pipeline] ── Stage 3 (cross-encoder logit > {DEFAULT_CE_THRESHOLD:.1f}) ───────")
    print(f"[rerank] Running cross-encoder (ms-marco-MiniLM-L-6-v2) on "
          f"{len(stage2_candidates)} candidate(s)...")
    cross_encoder = _get_cross_encoder_model()   # Phase 9: lazy singleton, loaded once at startup
    ce_scores     = cross_encoder.predict(
        [[original_query, c["text"]] for c in stage2_candidates]
    )

    # Print all CE scores so the caller can see the distribution
    print(f"[rerank] Cross-encoder logit scores (threshold = {DEFAULT_CE_THRESHOLD:.1f}):")
    for cand, ce_score in zip(stage2_candidates, ce_scores):
        verdict = "PASS" if float(ce_score) > DEFAULT_CE_THRESHOLD else "FAIL"
        snippet = cand["text"][:55].replace("\n", " ")
        print(f"  [{verdict}] ce={float(ce_score):+.3f}  [{cand['start']:.1f}s-{cand['end']:.1f}s]"
              f"  \"{snippet}\"")

    stage3_candidates = []
    for cand, ce_score in zip(stage2_candidates, ce_scores):
        if float(ce_score) > DEFAULT_CE_THRESHOLD:
            stage3_candidates.append({**cand, "_ce_score": float(ce_score)})

    rejected_ce = len(stage2_candidates) - len(stage3_candidates)
    print(f"[rerank] Stage 3 passed: {len(stage3_candidates)} / {len(stage2_candidates)} "
          f"(removed {rejected_ce} with logit <= {DEFAULT_CE_THRESHOLD:.1f}).")
    if stage3_candidates:
        ce_vals = sorted([c["_ce_score"] for c in stage3_candidates], reverse=True)
        print(f"  CE score range of survivors: min={ce_vals[-1]:.3f}  max={ce_vals[0]:.3f}")

    if not stage3_candidates:
        print("[pipeline] STOPPED at Stage 3 — all windows rejected by cross-encoder.")
        print(f"  All CE logits were <= {DEFAULT_CE_THRESHOLD:.1f}.")
        print("  This is unusual — it may indicate the query is unrelated to the video content.")
        return []

    # ── Stage 4: Groq LLM relevance gate ──────────────────────────────────────
    _eff_key = _get_effective_groq_key()   # Phase 8
    use_groq = _eff_key and not _eff_key.startswith("gsk_FILL_IN")
    print(f"\n[pipeline] ── Stage 4 (Groq LLM relevance, model={GROQ_MODEL}) ─────────────")
    if use_groq:
        print(f"[llm] Running Groq relevance check on {len(stage3_candidates)} candidate(s)...")
        stage4_candidates = []
        for cand in stage3_candidates:
            try:
                is_relevant, justification = groq_relevance_check(
                    original_query, cand["text"]
                )
                if is_relevant:
                    stage4_candidates.append(cand)
                    print(f"  [llm] KEPT  | {justification}")
                else:
                    preview = cand["text"][:80].replace("\n", " ")
                    print(f"  [llm] DROPPED | {justification} | \"{preview}...\"")
            except (GroqAuthError, GroqNetworkError, GroqServiceError):
                # Phase 10: hard stop — propagate typed errors immediately.
                # Do NOT fall back to the cross-encoder result for these; the
                # user must resolve the underlying issue (bad key / no internet
                # / service down) before clip search can continue.
                raise
            except Exception as e:
                print(f"  [llm] WARNING: Groq check failed ({e}). "
                      f"Keeping candidate (cross-encoder result trusted).")
                stage4_candidates.append(cand)

        rejected_llm = len(stage3_candidates) - len(stage4_candidates)
        print(f"[llm] Stage 4 passed: {len(stage4_candidates)} / {len(stage3_candidates)} "
              f"(Groq removed {rejected_llm} window(s)).")
    else:
        print("[llm] GROQ_API_KEY not configured — Stage 4 skipped (trusting cross-encoder).")
        stage4_candidates = stage3_candidates

    if not stage4_candidates:
        print("[pipeline] STOPPED at Stage 4 — Groq LLM marked all windows as irrelevant.")
        return []

    # ── Stage 5: Deduplication + gap enforcement ───────────────────────────────
    print(f"\n[pipeline] ── Stage 5 (dedup + gap enforcement) ────────────────────────────")
    final_candidates = deduplicate_and_space(stage4_candidates)
    deduped_count = len(stage4_candidates) - len(final_candidates)
    if deduped_count:
        print(f"[dedup] Stage 5 removed {deduped_count} duplicate/too-close window(s). "
              f"{len(final_candidates)} remaining.")
    else:
        print(f"[dedup] Stage 5: no duplicates removed. {len(final_candidates)} remaining.")

    # ── Top-N cap (optional) ───────────────────────────────────────────────────
    if top_n is not None and len(final_candidates) > top_n:
        print(f"[search] Applying --top cap: keeping {top_n} of {len(final_candidates)} clips.")
        final_candidates.sort(key=lambda x: x["score"], reverse=True)
        final_candidates = final_candidates[:top_n]

    # Final sort by start time for presentation
    final_candidates.sort(key=lambda x: x["start"])

    print(f"\n[pipeline] ── Pipeline complete ─────────────────────────────────────────────")
    print(f"[pipeline] {len(final_candidates)} clip(s) cleared all stages and are ready for export.")
    return final_candidates


# ---------------------------------------------------------------------------
# Padding — sentence-boundary-aware extension
# ---------------------------------------------------------------------------

def apply_sentence_padding(
    clip_start: float,
    clip_end: float,
    sentence_boundaries: list,
    padding: float,
) -> tuple[float, float]:
    """
    Extend clip_start backward and clip_end forward to the nearest clean
    sentence boundary, up to `padding` seconds in each direction.

    If no sentence boundary exists within `padding` seconds of the edge, the
    edge is not moved.  Raw seconds are never added blindly.

    Args:
        clip_start:          Current clip start time (already sentence-aligned).
        clip_end:            Current clip end time (already sentence-aligned).
        sentence_boundaries: Output of get_sentence_boundaries(all_segments).
        padding:             Maximum seconds to extend in each direction.

    Returns:
        (new_start, new_end) — both >= 0.
    """
    if padding <= 0:
        return max(0.0, clip_start), clip_end

    new_start = clip_start
    new_end   = clip_end

    # Extend start backward: look for the latest sentence start (next_start of
    # a previous boundary) that is <= clip_start and >= clip_start - padding.
    earliest_allowed = clip_start - padding
    best_start: float | None = None
    for b in reversed(sentence_boundaries):
        ns = b["next_start"]
        if ns <= clip_start and ns >= earliest_allowed:
            if best_start is None or ns > best_start:
                best_start = ns
    if best_start is not None and best_start < clip_start:
        new_start = best_start

    # Extend end forward: look for the earliest sentence boundary_end that is
    # >= clip_end and <= clip_end + padding.
    latest_allowed = clip_end + padding
    best_end: float | None = None
    for b in sentence_boundaries:
        be = b["boundary_end"]
        if be >= clip_end and be <= latest_allowed:
            if best_end is None or be < best_end:
                best_end = be
    if best_end is not None and best_end > clip_end:
        new_end = best_end

    return max(0.0, new_start), new_end


# ---------------------------------------------------------------------------
# Phase 11 — Clip boundary refinement
#
# Replaces the apply_sentence_padding(padding=0.0) no-op that was previously
# used in the server export path.  Four passes are applied in order:
#
#   Pass 1 — Sentence-boundary snap (±snap_radius seconds)
#       Aligns the clip start to the nearest sentence-start and the clip end
#       to the nearest sentence-end within snap_radius, using the existing
#       apply_sentence_padding logic.
#
#   Pass 2 — Backward context expansion (up to max_context_before seconds)
#       After snapping, checks whether a clean sentence boundary exists within
#       1 second of clip_start.  If not, the clip may be entering mid-sentence.
#       Look further back (up to max_context_before) for the nearest sentence
#       boundary and expand the start to include the preceding complete sentence.
#
#   Pass 3 — Forward context expansion (up to max_context_after seconds)
#       Same check at clip_end: if there is no clean sentence boundary within
#       1 second, look forward (up to max_context_after) to include the rest
#       of the ongoing thought.
#
#   Pass 4 — Trailing silence trim
#       If more than max_trailing_silence seconds of silence follows the last
#       spoken word before clip_end, snap clip_end back to the most recent
#       sentence boundary — clips should not hang on dead air.
#
# The function never shortens a clip below the window boundaries determined
# by the pipeline.  It only expands or trims the end; it never truncates
# content that was selected as relevant.
# ---------------------------------------------------------------------------

def _nearest_boundary_within(
    boundaries: list[dict],
    check_start: float,
    check_end: float,
    use_field: str,
) -> float | None:
    """
    Return the nearest boundary field value in the half-open interval
    [check_start, check_end], or None if no boundary exists there.

    use_field must be "boundary_end" or "next_start".
    """
    best: float | None = None
    for b in boundaries:
        val = b[use_field]
        if check_start <= val < check_end:
            if best is None:
                best = val
            elif use_field == "boundary_end":
                # For end snapping, prefer the earliest (closest to check_start)
                if val < best:
                    best = val
            else:
                # For start snapping, prefer the latest (closest to check_end)
                if val > best:
                    best = val
    return best


def _last_word_end_before(t: float, all_segments: list[dict]) -> float | None:
    """
    Return the word_end of the last segment whose spoken audio ends at or
    before time t, or None if no such segment exists.
    """
    best: float | None = None
    for seg in all_segments:
        we = seg.get("word_end", seg["end"])
        if we <= t:
            if best is None or we > best:
                best = we
    return best


def _next_word_start_after(t: float, all_segments: list[dict]) -> float | None:
    """
    Return the word_start of the first segment whose speech begins strictly
    after time t, or None if no such segment exists.
    """
    best: float | None = None
    for seg in all_segments:
        ws = seg.get("word_start", seg["start"])
        if ws > t:
            if best is None or ws < best:
                best = ws
    return best


def refine_clip_boundaries(
    clip_start: float,
    clip_end: float,
    all_segments: list[dict],
    sentence_boundaries: list[dict],
    snap_radius: float = 3.0,
    max_context_before: float = 15.0,
    max_context_after: float = 15.0,
    max_trailing_silence: float = 1.5,
) -> tuple[float, float]:
    """
    Phase 11: Four-pass clip boundary refinement for standalone clip quality.

    Args:
        clip_start:            Raw clip start from window word timestamps.
        clip_end:              Raw clip end from window word timestamps.
        all_segments:          Full transcript segment list (all segments in
                               the video, not just those in the window).
        sentence_boundaries:   Output of get_sentence_boundaries(all_segments).
        snap_radius:           Max seconds to snap start/end toward a sentence
                               boundary in Pass 1 (default 3 s).
        max_context_before:    Max seconds to expand backward in Pass 2
                               (default 15 s).
        max_context_after:     Max seconds to expand forward in Pass 3
                               (default 15 s).
        max_trailing_silence:  Max trailing silence before clip_end is trimmed
                               back in Pass 4 (default 1.5 s).

    Returns:
        (refined_start, refined_end) — both >= 0.
    """
    # ── Pass 1: sentence-boundary snap ──────────────────────────────────────
    new_start, new_end = apply_sentence_padding(
        clip_start, clip_end, sentence_boundaries, padding=snap_radius
    )

    # ── Pass 2: backward context expansion ──────────────────────────────────
    # Is there a clean sentence boundary within 1 s of new_start?
    # A clean start means a sentence ends (boundary_end) or begins (next_start)
    # within 1 s before new_start.
    has_clean_start = (
        _nearest_boundary_within(
            sentence_boundaries, new_start - 1.0, new_start + 0.5, "next_start"
        ) is not None
        or _nearest_boundary_within(
            sentence_boundaries, new_start - 1.0, new_start + 0.5, "boundary_end"
        ) is not None
    )

    if not has_clean_start:
        # Clip may be entering mid-sentence.  Look back for the nearest
        # sentence-start (next_start) that we can safely expand to.
        expansion_start_candidate = _nearest_boundary_within(
            sentence_boundaries,
            new_start - max_context_before,
            new_start - 1.0,
            "next_start",
        )
        if expansion_start_candidate is not None:
            print(
                f"  [refine] Expanding clip start {new_start:.2f}s → "
                f"{expansion_start_candidate:.2f}s (mid-sentence entry detected)."
            )
            new_start = expansion_start_candidate

    # ── Pass 3: forward context expansion ───────────────────────────────────
    # Expansion is only warranted when speech is tightly coupled past clip_end:
    # if the next spoken word starts within 1.0 s of clip_end AND there is no
    # sentence boundary nearby, the clip is likely cutting mid-sentence.
    # If the next speech is > 1.0 s away, there is already a natural pause —
    # no forward expansion (Pass 4 may still trim any trailing silence).
    next_speech = _next_word_start_after(new_end, all_segments)
    gap_after_end = (next_speech - new_end) if next_speech is not None else float("inf")

    has_clean_end = (
        gap_after_end > 1.0                       # natural pause after clip_end
        or _nearest_boundary_within(
            sentence_boundaries, new_end - 0.5, new_end + 1.0, "boundary_end"
        ) is not None
    )

    if not has_clean_end:
        # Tight coupling past clip_end with no nearby boundary — look forward
        # for the next sentence end to include the rest of the thought.
        expansion_end_candidate = _nearest_boundary_within(
            sentence_boundaries,
            new_end + 1.0,
            new_end + max_context_after,
            "boundary_end",
        )
        if expansion_end_candidate is not None:
            print(
                f"  [refine] Expanding clip end {new_end:.2f}s → "
                f"{expansion_end_candidate:.2f}s (mid-sentence exit detected)."
            )
            new_end = expansion_end_candidate

    # ── Pass 4: trailing silence trim ───────────────────────────────────────
    last_speech = _last_word_end_before(new_end, all_segments)
    if last_speech is not None:
        trailing_silence = new_end - last_speech
        if trailing_silence > max_trailing_silence:
            # Find the LATEST sentence boundary_end at or before last_speech —
            # i.e., the end of the last complete sentence before the silence.
            # Iterating reversed() gives us the most-recent boundary first.
            trimmed_end: float = last_speech  # fallback: raw word end
            for b in reversed(sentence_boundaries):
                if b["boundary_end"] <= last_speech:
                    trimmed_end = b["boundary_end"]
                    break
            print(
                f"  [refine] Trimming {trailing_silence:.2f}s trailing silence: "
                f"clip_end {new_end:.2f}s → {trimmed_end:.2f}s."
            )
            new_end = trimmed_end

    return max(0.0, new_start), new_end


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_clip(
    video_path: Path,
    start: float,
    end: float,
    output_path: Path,
    padding: float = 0.0,
) -> bool:
    """
    Cut a clip from video_path using ffmpeg with frame-accurate seeking.

    Uses the double-ss technique: first -ss (before -i) does a fast keyframe seek
    to ~10s before the target, then second -ss (after -i) decodes forward to the
    exact frame. Always re-encodes for accuracy.

    The `padding` parameter is kept for API compatibility but should be 0.0 when
    called from main() — padding is applied upstream via apply_sentence_padding().

    Returns True on success, False on failure.
    """
    padded_start = max(0.0, start - padding)
    padded_end   = end + padding
    duration     = padded_end - padded_start

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Fast seek to 10s before target, then precise decode to exact frame
    coarse_seek    = max(0.0, padded_start - 10.0)
    precise_offset = padded_start - coarse_seek

    cmd = [
        FFMPEG_BIN, "-y",
        "-ss", str(coarse_seek),
        "-i", str(video_path),
        "-ss", str(precise_offset),
        "-t", str(duration),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-avoid_negative_ts", "make_zero",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        print(f"  [ffmpeg] Error: {result.stderr.decode(errors='replace')[-300:]}")
        return False
    return True


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Search a video for semantically matching segments and export them as MP4 clips."
    )
    parser.add_argument("--video",   required=True, help="Path to the input MP4 file")
    parser.add_argument("--query",   required=True, help="Search phrase or theme (e.g. 'market outlook')")
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Optional cap on number of clips to export. "
             "Only clips that already passed all relevance gates are eligible. "
             "Omit to export every matching clip.",
    )
    parser.add_argument("--output",  default="./output", help="Directory to save exported clips (default: ./output)")
    parser.add_argument(
        "--window-size",
        type=int,
        default=DEFAULT_WINDOW_SIZE,
        help=f"Number of sentences to merge into each search window (default: {DEFAULT_WINDOW_SIZE})",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=DEFAULT_STEP,
        help=f"Number of sentences to advance between windows (default: {DEFAULT_STEP})",
    )
    parser.add_argument(
        "--whisper-model",
        choices=["tiny", "base", "small", "medium", "large"],
        default="small",
        help="Whisper model size to use for transcription (default: small)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=f"Cosine similarity threshold (0–1). Default: {DEFAULT_COSINE_THRESHOLD}. "
             f"Lower values return more (potentially less relevant) clips.",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.0,
        help="Maximum seconds to extend each clip toward the nearest sentence boundary "
             "before/after the clip edge. Extension only occurs if a clean boundary "
             "exists within this range. Default: 0 (no extension).",
    )
    parser.add_argument(
        "--groq-api-key",
        default=None,
        help="Deprecated — Groq key is now hard-coded as GROQ_API_KEY in clip_search.py. "
             "This flag is accepted for backwards compatibility but is ignored.",
    )
    args = parser.parse_args()

    # --- Validate inputs ---
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)
    if video_path.suffix.lower() != ".mp4":
        print(f"Warning: Expected an .mp4 file, got '{video_path.suffix}'. Proceeding anyway.")

    check_ffmpeg()

    # --- Step 1: Transcribe ---
    segments = transcribe_video(video_path, args.whisper_model)

    if not segments:
        print("Error: Transcription produced no segments. The video may have no speech.")
        sys.exit(1)

    # --- Step 2: Print transcription (unchanged output) ---
    print_transcription(segments)

    # --- Step 3: Build sliding windows ---
    windows = build_windows(segments, args.window_size, args.step)

    if not windows:
        print("Error: Could not build search windows from transcript.")
        sys.exit(1)

    print(f"\n[pipeline] Built {len(windows)} sliding windows "
          f"(window_size={args.window_size}, step={args.step})")

    # --- Step 4: Multi-stage relevance filtering ---
    matches = find_matching_segments(
        windows,
        args.query,
        top_n=args.top,
        threshold=args.threshold,
    )

    # Exit cleanly with no files created if nothing passed all gates
    if not matches:
        print(f"\nNo segments found matching '{args.query}' above the relevance threshold.")
        print(
            "No output files were created.\n"
            "Tips:\n"
            "  • Lower the cosine threshold:  --threshold 0.30\n"
            "  • Try a different or broader query\n"
            "  • Use a larger Whisper model:  --whisper-model medium"
        )
        sys.exit(0)

    print(f"\n[pipeline] {len(matches)} clip(s) cleared all relevance gates.")

    # --- Step 5: Compute sentence boundaries for boundary refinement ---
    sentence_boundaries = get_sentence_boundaries(segments)

    # --- Step 6: Export ---
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[export] Exporting {len(matches)} clip(s) to {output_dir}/...")
    exported = []

    for i, match in enumerate(matches, start=1):
        window_segs = match.get("segments", [])
        if window_segs:
            clip_start = window_segs[0].get("word_start", window_segs[0]["start"])
            clip_end   = window_segs[-1].get("word_end",   window_segs[-1]["end"])
        else:
            clip_start = match["start"]
            clip_end   = match["end"]

        # Phase 11: four-pass boundary refinement (snap, context expansion, trim)
        # The --padding argument still controls the snap_radius for CLI users
        # (defaults to 0.0 for backward compatibility; 3.0 is the server default).
        snap_radius = args.padding if args.padding > 0 else 3.0
        padded_start, padded_end = refine_clip_boundaries(
            clip_start, clip_end, segments, sentence_boundaries,
            snap_radius=snap_radius,
        )

        clip_name = f"clip_{i:02d}.mp4"
        clip_path = output_dir / clip_name
        success   = export_clip(video_path, padded_start, padded_end, clip_path, padding=0.0)

        if success:
            exported.append((i, match, clip_path, padded_start, padded_end))
            print(f"  Saved {clip_name}")
        else:
            print(f"  Warning: Failed to export clip {i} — skipping.")

    if not exported:
        print("\nError: All clip exports failed. Check that ffmpeg is working correctly.")
        sys.exit(1)

    # --- Step 7: Print summary ---
    print(f'\n=== Results for: "{args.query}" ===')
    for i, match, clip_path, out_start, out_end in exported:
        start_ts = format_timestamp(out_start)
        end_ts   = format_timestamp(out_end)
        score    = match["score"]
        preview  = match["text"]
        print(f'Clip {i} — [{start_ts} -> {end_ts}] (score: {score:.2f}) -> {clip_path}')
        print(f'  "{preview}"')


if __name__ == "__main__":
    main()
