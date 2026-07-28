# -*- mode: python ; coding: utf-8 -*-
"""
clipper-backend.spec — PyInstaller build spec for the Clipper sidecar binary.

This spec bundles server.py (the FastAPI/uvicorn backend) together with every
Python dependency (Whisper, sentence-transformers, torch, groq, etc.) and the
ffmpeg binary into a single self-contained executable.

Build (from the project root):
    pyinstaller clipper-backend.spec

Output:
    dist/clipper-backend/    ← one-dir bundle (launcher + _internal/)

The platform-specific build script (build_backend.sh on macOS,
build_backend.ps1 on Windows) runs this spec automatically and renames the
output binary with the correct Tauri target-triple suffix before handing off
to `cargo tauri build`.

Requirements on the build machine:
  - Python 3.11+ with all dependencies from requirements.txt installed
  - ffmpeg in PATH:
      macOS:   brew install ffmpeg
      Windows: winget install Gyan.FFmpeg  (or choco install ffmpeg)
  - PyInstaller  (pip install pyinstaller)
"""

import shutil
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Locate system ffmpeg at build time.
#
# shutil.which() is cross-platform — works on macOS, Linux, and Windows.
# On Windows, ffmpeg ships as ffmpeg.exe and shutil.which returns the full
# path including the .exe extension.
#
# The binary is bundled into the executable so it is available at runtime
# without the user having ffmpeg installed.  The Python code in
# clip_search.py checks sys._MEIPASS for the binary at startup.
# ---------------------------------------------------------------------------

def _find_ffmpeg_binary() -> str:
    path = shutil.which("ffmpeg")
    if path:
        return path
    platform_hint = (
        "brew install ffmpeg" if sys.platform == "darwin"
        else "winget install Gyan.FFmpeg   (or: choco install ffmpeg)"
        if sys.platform == "win32"
        else "sudo apt install ffmpeg"
    )
    raise RuntimeError(
        f"ffmpeg not found on this machine.\n"
        f"Install it before building:\n  {platform_hint}"
    )

ffmpeg_bin = _find_ffmpeg_binary()
print(f"[clipper-backend.spec] Bundling ffmpeg from: {ffmpeg_bin}")

# On Windows, PyInstaller preserves the .exe extension when collecting
# binaries into _internal/.  clip_search._find_ffmpeg() probes for both
# "ffmpeg" and "ffmpeg.exe" inside sys._MEIPASS, so no code change is
# needed in clip_search.py — the binary is found regardless of extension.

# ---------------------------------------------------------------------------
# Locate NLTK data (punkt_tab tokenizer).
#
# NLTK downloads data to ~/nltk_data by default.  We bundle it so users
# do not need an internet connection for the tokenizer step.
# ---------------------------------------------------------------------------

import nltk
import os

nltk_data_dirs = nltk.data.path
nltk_datas = []
for nltk_dir in nltk_data_dirs:
    punkt_tab = Path(nltk_dir) / "tokenizers" / "punkt_tab"
    if punkt_tab.exists():
        # Include the entire punkt_tab directory under nltk_data/tokenizers/
        nltk_datas.append((str(punkt_tab), "nltk_data/tokenizers/punkt_tab"))
        print(f"[clipper-backend.spec] Bundling NLTK punkt_tab from: {punkt_tab}")
        break

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

block_cipher = None

a = Analysis(
    ["server.py"],
    pathex=["."],

    # Bundle ffmpeg binary alongside the Python archive.
    # The destination "." places it in the root of sys._MEIPASS at runtime.
    binaries=[
        (ffmpeg_bin, "."),
    ],

    datas=nltk_datas,

    hiddenimports=[
        # ── uvicorn internals ─────────────────────────────────────────────
        "uvicorn",
        "uvicorn.logging",
        "uvicorn.loops",
        "uvicorn.loops.auto",
        "uvicorn.loops.asyncio",
        "uvicorn.protocols",
        "uvicorn.protocols.http",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.http.h11_impl",
        "uvicorn.protocols.websockets",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan",
        "uvicorn.lifespan.on",
        "uvicorn.lifespan.off",
        "uvicorn.middleware",
        "uvicorn.middleware.proxy_headers",
        # ── starlette / fastapi ───────────────────────────────────────────
        "starlette.routing",
        "starlette.middleware",
        "starlette.middleware.cors",
        "starlette.staticfiles",
        "starlette.responses",
        "fastapi",
        "fastapi.middleware",
        "fastapi.middleware.cors",
        "fastapi.staticfiles",
        # ── pydantic (used by FastAPI) ─────────────────────────────────────
        "pydantic",
        "pydantic.v1",
        # ── torch ─────────────────────────────────────────────────────────
        "torch",
        "torch.nn",
        "torch.nn.functional",
        "torch.utils",
        "torch.utils.data",
        # ── sentence-transformers / transformers ───────────────────────────
        "sentence_transformers",
        "sentence_transformers.models",
        "transformers",
        "transformers.modeling_utils",
        "huggingface_hub",
        "huggingface_hub.file_download",
        # ── whisper ───────────────────────────────────────────────────────
        "whisper",
        "whisper.audio",
        "whisper.decoding",
        "whisper.model",
        "whisper.tokenizer",
        # ── groq ──────────────────────────────────────────────────────────
        "groq",
        "httpx",
        "httpx._transports",
        "httpx._transports.default",
        # ── ML / numeric ──────────────────────────────────────────────────
        "numpy",
        "scipy",
        "scipy.special",
        "sklearn",
        "sklearn.metrics",
        # ── rank_bm25 ─────────────────────────────────────────────────────
        "rank_bm25",
        # ── nltk ──────────────────────────────────────────────────────────
        "nltk",
        "nltk.tokenize",
        "nltk.tokenize.punkt",
        # ── multipart ─────────────────────────────────────────────────────
        "multipart",
        "python_multipart",
    ],

    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Heavy test/dev-only packages that ship with torch but are not needed.
        "torch.testing",
        "torch.distributed",
        "caffe2",
        "onnxruntime",
        # Jupyter / IPython (often dragged in transitively)
        "IPython",
        "jupyter",
        "notebook",
        # Tk/Tcl GUI toolkit (dragged in transitively, unused by this headless server)
        "tkinter",
        "_tkinter",
        "matplotlib",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# ---------------------------------------------------------------------------
# One-dir mode (replaces one-file EXE).
# ---------------------------------------------------------------------------

exe = EXE(
    pyz,
    a.scripts,
    [],                    # binaries/datas go to COLLECT below, not into the exe
    exclude_binaries=True, # one-dir: keep all .dylibs/.so in _internal/
    name="clipper-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,    # stripping can break torch on macOS
    upx=False,      # UPX is unreliable with ML binaries
    console=True,   # stdout/stderr visible in Tauri dev shell; silenced in release
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,       # None → native arch; pass "universal2" for fat binary
    codesign_identity=None, # Signed by Tauri build pipeline, not PyInstaller
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="clipper-backend",
)
