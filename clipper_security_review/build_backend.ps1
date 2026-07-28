# =============================================================================
# scripts/build_backend.ps1
#
# Windows build script for Clipper.
# Produces a signed NSIS installer (.exe) for distribution to Windows users.
#
# Run from the project root in a PowerShell terminal:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass   # first time only
#   .\scripts\build_backend.ps1
#
# Prerequisites (all must be in PATH):
#   - Python 3.11+  with requirements.txt installed
#       winget install Python.Python.3.11
#   - ffmpeg
#       winget install Gyan.FFmpeg   (or: choco install ffmpeg)
#   - Rust / cargo  (https://rustup.rs)
#       winget install Rustlang.Rustup
#   - Visual Studio Build Tools with MSVC (required by Rust on Windows)
#       winget install Microsoft.VisualStudio.2022.BuildTools
#   - Node + npm
#       winget install OpenJS.NodeJS
#   - Tauri CLI
#       cargo install tauri-cli
#
# The TAURI_SIGNING_PRIVATE_KEY environment variable must be set for the
# auto-updater bundles to be produced alongside the installer.
# See RELEASE_GUIDE.md for setup instructions.
# =============================================================================

$ErrorActionPreference = "Stop"

# -- Colour helpers ------------------------------------------------------------
function Info    { param($msg) Write-Host "[build] $msg" -ForegroundColor Cyan }
function Success { param($msg) Write-Host "[build] $msg" -ForegroundColor Green }
function Warn    { param($msg) Write-Host "[build] $msg" -ForegroundColor Yellow }
function Die     { param($msg) Write-Host "[build] ERROR: $msg" -ForegroundColor Red; exit 1 }

# -- Ensure we are running from the project root -------------------------------
$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot
Info "Project root: $ProjectRoot"

# -- Check prerequisites -------------------------------------------------------
Info "Checking prerequisites..."

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Die "python not found. Install Python 3.11+: winget install Python.Python.3.11"
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Die "ffmpeg not found. Install it: winget install Gyan.FFmpeg   (or: choco install ffmpeg)"
}
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Die "cargo not found. Install Rust: https://rustup.rs"
}
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Die "node not found. Install Node.js: winget install OpenJS.NodeJS"
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Die "npm not found. Install Node.js: winget install OpenJS.NodeJS"
}

# Tauri CLI -- try cargo tauri, then npx tauri
$TauriCmd = $null
try { cargo tauri --version 2>$null | Out-Null; $TauriCmd = "cargo tauri" } catch {}
if (-not $TauriCmd) {
    try { npx tauri --version 2>$null | Out-Null; $TauriCmd = "npx tauri" } catch {}
}
if (-not $TauriCmd) {
    Die "Tauri CLI not found. Install: cargo install tauri-cli"
}
Info "Tauri CLI: $TauriCmd"

$PythonVersion = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Info "Python version: $PythonVersion"

# -- Install PyInstaller if missing --------------------------------------------
$HasPyInstaller = python -c "import PyInstaller; print('ok')" 2>$null
if ($HasPyInstaller -ne "ok") {
    Info "PyInstaller not found -- installing..."
    python -m pip install pyinstaller --quiet
}
$PyInstallerVersion = python -c "import PyInstaller; print(PyInstaller.__version__)"
Info "PyInstaller version: $PyInstallerVersion"

# -- Detect target triple ------------------------------------------------------
$TargetTriple = (rustc -vV 2>$null) | Select-String "^host:" | ForEach-Object { $_ -replace "host:\s*", "" }
if (-not $TargetTriple) {
    Die "Could not detect Rust target triple. Is rustc installed?"
}
Info "Target triple: $TargetTriple"

$SidecarName = "clipper-backend"
$SidecarDest = "src-tauri\binaries\${SidecarName}-${TargetTriple}.exe"

# -- Build the PyInstaller bundle ----------------------------------------------
Info "Building Python sidecar with PyInstaller..."
Info "This takes 5-15 minutes on first run (compiling torch + ML libraries)."
Write-Host ""

# Clean previous PyInstaller output
if (Test-Path "dist\$SidecarName")   { Remove-Item -Recurse -Force "dist\$SidecarName" }
if (Test-Path "build\$SidecarName")  { Remove-Item -Recurse -Force "build\$SidecarName" }

python -m PyInstaller clipper-backend.spec --noconfirm --clean
if ($LASTEXITCODE -ne 0) {
    Die "PyInstaller build failed. Review the output above for errors."
}

# One-dir mode: output is dist\clipper-backend\clipper-backend.exe + _internal\
if (-not (Test-Path "dist\$SidecarName")) {
    Die "PyInstaller did not produce dist\$SidecarName\. Check the output above."
}
if (-not (Test-Path "dist\$SidecarName\$SidecarName.exe")) {
    Die "PyInstaller one-dir binary not found at dist\$SidecarName\$SidecarName.exe"
}
Success "PyInstaller build complete: dist\$SidecarName\"

# -- Copy sidecar binary into Tauri binaries directory -------------------------
Info "Copying sidecar binary to $SidecarDest..."
New-Item -ItemType Directory -Force -Path "src-tauri\binaries" | Out-Null
Copy-Item "dist\$SidecarName\$SidecarName.exe" $SidecarDest -Force
Success "Sidecar binary ready: $SidecarDest"

# -- Install frontend npm dependencies -----------------------------------------
Info "Installing frontend dependencies..."
Push-Location ui
npm install --silent
if ($LASTEXITCODE -ne 0) { Pop-Location; Die "npm install failed." }
Pop-Location
Success "Frontend dependencies installed."

# -- Check for update signing key ---------------------------------------------
if (-not $env:TAURI_SIGNING_PRIVATE_KEY) {
    Warn "TAURI_SIGNING_PRIVATE_KEY is not set."
    Warn "The .nsis.zip update bundle and .sig file will NOT be produced."
    Warn "Auto-updates will not work for this release."
    Warn ""
    Warn "To include update bundles, set the key before running this script:"
    Warn '  $env:TAURI_SIGNING_PRIVATE_KEY = "<your base64 private key>"'
    Warn ""
    Warn "See RELEASE_GUIDE.md -> 'One-Time Setup: Update Signing Key' for details."
    Warn ""
    $reply = Read-Host "Continue without update signing? [y/N]"
    if ($reply -notmatch "^[Yy]$") {
        Die "Aborted. Set TAURI_SIGNING_PRIVATE_KEY and try again."
    }
} else {
    Info "Update signing key found -- updater bundles will be produced."
}

# -- Run Tauri build (NSIS installer + updater artifacts) ---------------------
Info "Running Tauri build (NSIS installer)..."
Write-Host ""
Invoke-Expression "$TauriCmd build --bundles nsis"
if ($LASTEXITCODE -ne 0) {
    Die "Tauri build failed. Review the output above."
}
Write-Host ""
Success "Tauri build complete."

$BundleDir   = "src-tauri\target\release\bundle\nsis"
$InternalSrc = "dist\$SidecarName\_internal"
$InternalDst = "$BundleDir\_internal"

if (Test-Path $InternalSrc) {
    Info "Copying _internal\ into NSIS bundle output for verification..."
    if (Test-Path $InternalDst) { Remove-Item -Recurse -Force $InternalDst }
    Copy-Item -Recurse $InternalSrc $InternalDst
    Success "_internal\ copied to $InternalDst"
    Warn "IMPORTANT: The NSIS installer does not automatically include _internal\."
    Warn "See RELEASE_GUIDE.md -> 'Windows Notes: _internal directory' for packaging instructions."
} else {
    Warn "_internal\ not found at $InternalSrc -- was the PyInstaller build successful?"
}

Write-Host ""
Success "Build complete!"
