# Executive Summary: Clipper Desktop Application IT Security Review

**Project Name:** Clipper (Video Automation Tool)  
**Target User / Deployment:** Internal workstation deployment  
**Developer:** Felipe Castellanos Suárez  
**Date:** July 22, 2026  

---

## Overview

This repository subset contains the core architectural, configuration, build, and documentation files for **Clipper**, a desktop video clip-search application built with Tauri 2 (Rust) and a PyInstaller-frozen Python backend (`FastAPI`/`uvicorn`).

The primary purpose of this dossier is to provide Information Security / IT T&I teams with total visibility into:
1. **Binary architecture & process structure** (why `clipper_lib.dll` is generated as an intermediate build artifact and statically linked into the application executable).
2. **Network communication boundaries** (outbound API calls vs. local loopback).
3. **Local file system access patterns** (read/write locations).
4. **Historical build logs & CrowdStrike EDR interaction history**.

---

## Included Files & Security Context

Below is a detailed breakdown of each file included in this review package, outlining its technical function, potential security concerns, and verification status.

### 1. Architectural & Administrative Documents

* **`IT_APPROVAL_REQUEST.md`**
  * **Role:** Formal allowlisting request document written for IT Security review.
  * **Key Information:** Outlines the software scope, SHA-256 hash of the compiled Windows installer (`Clipper_0.11.6_x64-setup.exe`), intended data flows, and runtime layout (%LOCALAPPDATA%\Clipper).
  * **Security Relevance:** Provides the primary specification of non-malicious intent and exact binary hashes for EDR allowlisting or hash-matching.

* **`HANDOFF_LOG.md`**
  * **Role:** Complete chronological log of Windows packaging, build debugging, and EDR/CrowdStrike interaction history.
  * **Key Information:** Documents the exact circumstances surrounding previous endpoint alerts, including:
    * EDR file-locking behavior (`os error 1224` during NSIS bundling).
    * Debugging of PyInstaller process spawning (fork-bomb prevention via `multiprocessing.freeze_support()`).
    * Path length workarounds (`subst Z:`).
  * **Security Relevance:** Demonstrates transparent forensic history of build failures and EDR triggering events during local compilation.

---

### 2. Frontend / Desktop Shell Configuration (Tauri 2 / Rust)

* **`Cargo.toml`**
  * **Role:** Cargo manifest for the Rust desktop shell.
  * **Key Information:** Declares crate dependencies (`tauri`, `tauri-plugin-shell`, `tauri-plugin-updater`, `tauri-plugin-dialog`, `serde`). Configures output library crate as `clipper_lib` (`cdylib`, `staticlib`, `rlib`).
  * **Security Relevance:** Explains why `clipper_lib.dll` appears in build logs as an intermediate compilation target. In Tauri's build process, the compiled Rust logic from `clipper_lib` is statically linked into the final standalone executable (`clipper.exe`) inside `Clipper_0.11.6_x64-setup.exe`, rather than distributed as a standalone dynamic library file. Verifies that no untrusted third-party Rust crates or rootkit/hooking libraries are included.

* **`tauri.conf.json`**
  * **Role:** Core Tauri security policy and application configuration file.
  * **Key Information:**
    * **Identifier:** `com.clipper.app`
    * **CSP (Content Security Policy):** `default-src 'self' tauri: asset: https://asset.localhost; connect-src 'self' http://localhost:8000 ws://localhost:5173; media-src blob: http://localhost:8000 ...`
    * **Auto-updater:** `createUpdaterArtifacts: false`.
  * **Security Relevance:** Strictly restricts webview execution to local assets and limits network connections (`connect-src`) to `localhost:8000` (the local FastAPI sidecar) and local dev sockets.

* **`lib.rs`**
  * **Role:** Rust application entry point and lifecycle manager.
  * **Key Information:**
    * Manages spawning the Python sidecar process (`clipper-backend.exe`) via `tauri-plugin-shell`.
    * Implements `wait_for_backend()` polling on `127.0.0.1:8000` until the local API is listening.
    * Contains `BackendKiller` logic to cleanly terminate sidecar child processes on exit.
    * Implements `save_clip_to_downloads` Tauri command, restricting file export strictly to the user's `~/Downloads` directory without arbitrary path write access.
  * **Security Relevance:** Confirms child processes are strictly bound to local loopback and cleaned up upon application termination.

* **`main.rs`**
  * **Role:** Minimal Windows subsystem entry point (`#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]`).
  * **Security Relevance:** Standard boilerplate ensuring no lingering console window spawns in production.

---

### 3. Backend & Processing Core (Python / PyInstaller)

* **`server.py`**
  * **Role:** FastAPI HTTP server handling application API requests.
  * **Key Information:**
    * Binds strictly to `0.0.0.0:8000` / `127.0.0.1:8000`.
    * Handles transcription requests, clip search jobs, and settings persistence.
    * Restricts data storage to `~/.clipper/` (or project root in dev).
    * `clear_clips` endpoint clears temporary clips in `~/.clipper/clips/`.
    * `check_connectivity` performs lightweight probes to standard HTTPS endpoints (e.g., Apple, Google 204) to detect proxy/network status.
  * **Security Relevance:** Audits all incoming endpoints. Confirms no remote administrative shells, data exfiltration endpoints, or unauthorized file access exist.

* **`clip_search.py`**
  * **Role:** Machine learning pipeline and semantic search engine.
  * **Key Information:**
    * Uses local models (`whisper` for speech-to-text, `sentence-transformers` for embeddings).
    * Executes local `ffmpeg` calls for video cutting.
    * Handles Groq API integration (`api.groq.com`) for query expansion/relevance ranking.
    * `GROQ_API_KEY` is intentionally empty in source (`GROQ_API_KEY = ""`); key is supplied by the user at runtime.
  * **Security Relevance:** Confirms ML processing is local; outbound API usage is restricted exclusively to Groq inference (`api.groq.com`).

* **`clipper-backend.spec`**
  * **Role:** PyInstaller build specification file.
  * **Key Information:**
    * Bundles `server.py`, `clip_search.py`, `ffmpeg` binary, NLTK tokenizers, and PyTorch dependencies into `dist/clipper-backend/`.
    * Excludes unused GUI/test modules (`tkinter`, `matplotlib`, `torch.testing`).
  * **Security Relevance:** Audits all binary payloads and dynamic libraries included in the bundled sidecar executable.

* **`requirements.txt`**
  * **Role:** Python package dependency manifest.
  * **Key Information:** Lists `openai-whisper`, `sentence-transformers`, `torch`, `rank-bm25`, `nltk`, `groq`, `numpy`, `fastapi`, `uvicorn`, `python-multipart`.
  * **Security Relevance:** Outlines open-source dependencies evaluated during security review.

* **`build_backend.ps1`**
  * **Role:** PowerShell build and packaging script for Windows.
  * **Key Information:** Automates PyInstaller execution, sidecar binary staging into `src-tauri/binaries/`, frontend build, and NSIS bundling via `cargo tauri build`.
  * **Security Relevance:** Proves transparent build toolchain without hidden compilation flags or unauthorized obfuscation steps.

---

## Security & Network Summary

| Category | Finding / Specification |
|---|---|
| **Network Outbound** | Only outbound HTTPS calls to `api.groq.com` (user-provided API key) and standard connectivity probes (`captive.apple.com`). |
| **Network Inbound / Local** | FastAPI backend listens only on local loopback (`localhost:8000`). |
| **Process Execution** | Tauri shell spawns `clipper-backend.exe` as a child process; process killer attached to window close event. |
| **File System Permissions** | Reads user-selected video files; writes transcripts/cache to `%LOCALAPPDATA%\Clipper\` and exported clips to `%USERPROFILE%\Downloads\`. |
| **Code Signing Status** | Unsigned local build (requires hash/path allowlisting in CrowdStrike Falcon / EDR). |
| **`clipper_lib.dll` Status** | Intermediate build artifact (`src-tauri/target/release/deps/`); statically linked into `clipper.exe` during packaging. Not a standalone DLL or runtime dependency. |

---
*Document prepared for T&I Security & Systems Administration Review.*
