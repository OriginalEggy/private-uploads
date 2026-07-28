# Request: Allowlist "Clipper" desktop application

**Requested by:** Felipe Castellanos Suárez (castellanos.felipe@hotmail.com)
**Date:** 2026-07-21

## What this is

"Clipper" is a small, internal, single-purpose desktop tool built for one colleague's personal
workflow. It is not a company product and is not distributed publicly. It takes a video file the user
already has, transcribes the audio locally, and lets her search the transcript in plain English to pull
out short clips. All processing happens locally on the user's machine — the only network calls are to
Groq's cloud API (using the user's own free personal API key, entered by her in the app's Settings
screen) for one part of the transcript search.

## Why it needs review

This app is unsigned. It was built by an individual developer (not a company with a code-signing
certificate) using an open-source desktop framework (Tauri) with a bundled Python backend. Windows
SmartScreen and endpoint security tools have no reputation history for a brand-new, individually-built
binary like this, so they may warn or block it by default. That is expected, standard behavior for any
new unsigned executable, not a sign of anything malicious in this specific file — but it does need an
explicit allow decision to run smoothly on a managed machine.

## Files requesting approval

| File | SHA-256 |
|---|---|
| `Clipper_0.11.6_x64-setup.exe` | `dc679f123b6cbcfebb9c9e62da768b875b82fff3b4fc88915f42c94eb5781e55` |

(A second file, `Clipper_internal_0.11.6.zip`, is a data/runtime bundle — Python, PyTorch, Whisper model
files — extracted alongside the installed app. It is not an executable and does not need separate
allowlisting, but is listed here for completeness: it should land at
`%LOCALAPPDATA%\Clipper\_internal\` after installation.)

## What it does technically (for a reviewer's benefit)

- **Shell**: Tauri 2 (Rust) — a lightweight, open-source alternative to Electron. Renders a local web UI
  in an OS-native webview; no remote content is loaded.
- **Backend**: a Python/FastAPI server, bundled as a PyInstaller-frozen executable, launched by the
  Tauri shell as a child process and listening only on `localhost:8000` (not exposed to the network).
  Runs: OpenAI's open-source Whisper model (audio transcription) and `sentence-transformers`
  (semantic search over the transcript) — both run fully offline/locally.
- **Network activity**: one outbound HTTPS call per search, to Groq's public inference API
  (`api.groq.com`), authenticated with a key the end user supplies herself. No telemetry, no analytics,
  no other outbound calls.
- **Persistence**: reads/writes only within the user's own file system — the video file she opens,
  a local cache directory, and a `Downloads` folder for exported clips. No registry changes beyond
  standard NSIS install/uninstall entries.
- **No auto-update mechanism is active** in this build (intentionally disabled for this release — no
  code-signing key exists yet to sign update payloads, so the updater cannot silently push changes).

## What we're asking for

Please allowlist (or otherwise approve) the file above for the one named user's workstation, by
whichever mechanism your team normally uses (SHA-256 hash allowlist, publisher exception, or a
one-time manual approval). Happy to answer any follow-up questions or provide the source code for
review — this is a small, single-file-scope project, not a large codebase.
